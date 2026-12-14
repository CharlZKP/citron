require_relative 'generation'

require_relative 'log'

module Citron
  # One resident sequence. The token history describes the KV actually written on
  # device, including any accepted draft tokens. Checkpoints only belong to this history.
  class PromptCache
    SPACING = 8192
    MAX_CHECKPOINTS = 32
    Parked = Struct.new(:key, :tokens, :kv, :target, :draft, :checkpoints, :bytes)
    attr_reader :cached_tokens

    def initialize(model, vocab, capacity, draft: nil, looped: nil, langfix: false, gpu_index: nil, sessions: 4, ram_mib: 8192, prefill_batch: nil,
                   dflash2_width: 8, dflash2_confidence: 0.35, heretic: nil)
      @heretic = heretic && GGUF.new(heretic)
      raise ArgumentError, 'DFlash2 width must be 2, 4 or 8' unless [2,4,8].include?(dflash2_width)
      raise ArgumentError, 'DFlash2 confidence must be between 0 and 1' unless (0.0..1.0).cover?(dflash2_confidence)
      @dflash2_width, @dflash2_confidence = dflash2_width, dflash2_confidence
      @looped = Weights.loop_adapter(looped) if looped
      @langfix = langfix
      @prefill_batch = prefill_batch
      @session_limit, @budget = sessions, ram_mib*1024**2
      @parked = []
      @checkpoints = {}
      @model, @vocab, @capacity, @draft, @gpu_index = model, vocab, capacity, draft, gpu_index
    end

    def close
      @parked.clear
      release_graph
    end

    private def release_graph
      @lifetime&.close
      @lifetime = @configuration = @target = @drafter = nil
      @checkpoints = {}
    end

    attr_reader :weights_mode

    def generate(ids, limit, sampling:, seed:, reuse:, key: nil, timings: nil, weights: :normal, &emit)
      sampling = sampling.for_generation(@vocab, ids)
      bind(sampling,ids.size-1)
      use_weights(weights)
      # KV and recurrent state depend on the weights: heretic sessions never share a key with normal ones.
      key = "heretic\0#{key}" if weights == :heretic
      boundary = ids.size - 1
      position = select_session(key,ids,boundary,reuse)
      unless position == @target.position
        target_state, draft_state = @checkpoints[position]
        @target.rewind(position,target_state)
        @drafter&.rewind(draft_state)
        @checkpoints.delete_if { |n,_| n > position }
      end
      trim_parked(@session_limit-1, @checkpoints.size*state_bytes)
      @key = key
      @target.rope_plan = Vision.plan(ids)
      @cached_tokens = @target.position
      fresh = ids.size - @cached_tokens - (limit.zero? ? 1 : 0)
      timings&.start_prompt(fresh, @cached_tokens)
      @drafter&.flush_injection
      while @target.position < boundary
        pos = @target.position
        stop = [boundary, (pos / SPACING + 1) * SPACING].min
        if @drafter && stop-pos > 2048
          # Everything before this suffix falls out of the drafter's sliding window.
          @drafter.rewind(nil)
        end
        @target.prefill(ids.slice(pos,stop-pos)) do |first,n|
          timings&.prefill_progress(n)
          next unless @drafter
          offset = [stop-2048-first,0].max
          retained = [n-2048,0].max
          (offset...n).step(32) do |i|
            @drafter.inject(first+i,[32,n-i].min,source_row:i-retained)
          end
        end
        checkpoint(stop)
      end
      if limit.zero?
        timings&.finish_prompt
        return
      end

      rng = Random.new(seed)
      @target.langfix_phase = LangFixPhase.new(@vocab,ids) if @langfix
      row = @target.step(ids.last)
      token = sampling.sample(row,rng)
      timings&.finish_prompt
      if @drafter
        @drafter.inject(boundary,1,defer:true)
        adaptive = DFlash2::AdaptiveWindow.new if sampling.greedy_throughout?
        rounds,_,proposed,accepted,_ = DFlash2.decode(@target,@drafter,@vocab,token,limit,@capacity,@dflash2_width,sampling,rng,
                                                      Random.new(seed ^ 0x85ebca6b),@dflash2_confidence,adaptive,&emit)
        timings&.record_draft(rounds,proposed,accepted)
      else
        limit.times do |i|
          break if Vocab.eog?(@vocab,token)
          yield token
          sampling = sampling.after_token(token)
          token = sampling.sample(@target.step(token),rng) if i+1 < limit
        end
      end
    rescue StandardError
      # A failed dispatch may already have changed part of the device state.
      release_graph
      raise
    end

    private

    def bind(sampling,prompt_tokens)
      # Record the long-prompt schedules once; the same graphs accept short tails.
      batch = @prefill_batch || Qwen4.prefill_batch(@capacity, model: @model, capacity: @capacity, verifier: !!@draft, looped: @looped)
      candidates = sampling.candidates
      key = [batch,candidates,sampling.presence_penalty,sampling.repetition_penalty]
      return if key == @configuration
      park(@session_limit) if @target
      first = @target.nil?
      release_graph
      started = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      Log.info('srv', 'load_model', first ? "loading weights onto the GPU (prefill batch #{batch}) ..." : "rebuilding GPU graphs (top-k #{candidates}) ...")
      @lifetime = Compute::Lifetime.new
      draft = DraftGraph.new(@draft,@dflash2_width,target:@model) if @draft
      Qwen4Verifier.open(@model,@capacity,gpu_index:@gpu_index,langfix:@langfix,candidates:candidates,sampling:sampling,
                         taps:draft ? draft.taps : [],batch:batch,ordinary:!draft,looped:@looped,device_features:true,
                         lifetime:@lifetime,prompt_tokens:prompt_tokens) do |target|
        @target = target
        draft&.run(buffers:target.draft_buffers,lifetime:@lifetime) { |handle| @drafter = handle }
      end
      @configuration = key
      load_overlay
      Log.info('srv', 'load_model', format('GPU ready in %.1f s', Process.clock_gettime(Process::CLOCK_MONOTONIC) - started))
    end

    # --heretic: keep both versions of each overlay tensor in host memory, in device layout. A fresh
    # graph always starts with the model's own weights.
    def load_overlay
      @weights_mode = :normal
      return unless @heretic
      started = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      @overlay = {}
      File.open(@heretic.path,'rb') do |io|
        @heretic.tensors.each_value do |t|
          @overlay[t.name] = [@target.read_weight(t.name), @target.device_bytes(io,t)]
        end
      end
      identical = @overlay.count { |_,(a,b)| a == b }
      Log.info('srv', 'load_model', format('heretic overlay: %d tensors, %.1f MiB each way%s, ready in %.2f s', @overlay.size,
                                           @overlay.sum { |_,(a,_)| a.bytesize } / 1048576.0,
                                           identical.zero? ? '' : " (#{identical} identical to the model)",
                                           Process.clock_gettime(Process::CLOCK_MONOTONIC) - started))
    end

    def use_weights(mode)
      raise ArgumentError, 'this server has no heretic weights (start it with --heretic)' if mode == :heretic && !@overlay
      return if mode == @weights_mode
      started = Process.clock_gettime(Process::CLOCK_MONOTONIC)
      @overlay.each { |name,pair| @target.write_weight(name, pair[mode == :heretic ? 1 : 0]) }
      @weights_mode = mode
      Log.info('srv', 'weights', format('switched to %s weights in %.0f ms', mode, (Process.clock_gettime(Process::CLOCK_MONOTONIC) - started)*1000))
    end

    def reusable(tokens, checkpoints, ids, boundary)
      n = 0
      max = [tokens.size,boundary].min
      n += 1 while n < max && ids[n] == tokens[n]
      return n if n == tokens.size
      checkpoints.keys.select { |pos| pos <= n }.max || 0
    end

    def select_session(key, ids, boundary, reuse)
      live = @target.tokens
      active = reuse && key == @key ? reusable(live,@checkpoints,ids,boundary) : 0
      best = nil
      position = active
      if reuse
        @parked.each do |entry|
          next unless entry.key == key
          n = reusable(entry.tokens,entry.checkpoints,ids,boundary)
          next if key.nil? && n*4 < entry.tokens.size
          best, position = entry, n if n > position
        end
      end
      if best
        @parked.delete_if { |entry| entry.equal?(best) }
        park unless key && key == @key
        @target.transfer_kv(position,best.kv)
        @target.tokens.replace(best.tokens.first(position))
        target_state,draft_state = if position == best.tokens.size
                                     [best.target,best.draft]
                                   else
                                     best.checkpoints.fetch(position)
                                   end
        @target.rewind(position,target_state)
        @drafter&.rewind(draft_state)
        @checkpoints = best.checkpoints.select { |n,_| n <= position }
      elsif !live.empty? && (key != @key || (reuse && !key && active*2 < live.size))
        park
      end
      if !best && key != @key
        # Different explicit identities have independent rollback histories.
        @checkpoints = {}
      end
      position
    end

    def state_bytes = @target.state_bytes + (@drafter&.state_bytes || 0)
    def parked_bytes = @parked.sum(&:bytes)

    def trim_parked(count, reserved_bytes)
      @parked.shift while !@parked.empty? && (@parked.size > count || parked_bytes+reserved_bytes > @budget)
    end

    def park(max_entries = @session_limit-1)
      tokens = @target.tokens
      return if tokens.empty? || max_entries.zero?
      bytes = @target.kv_bytes(tokens.size) + state_bytes + tokens.size*8
      return if bytes > @budget
      @parked.delete_if { |entry| entry.key == @key } if @key
      points = @checkpoints.dup
      points.shift until points.empty? || bytes + points.size*state_bytes <= @budget
      bytes += points.size*state_bytes
      trim_parked(max_entries-1, bytes)
      @parked << Parked.new(@key,tokens.dup,@target.transfer_kv(tokens.size),@target.snapshot,
                            @drafter&.snapshot,points,bytes)
    end

    def checkpoint(position)
      @checkpoints.delete_if { |n,_| n % SPACING != 0 }
      bytes = state_bytes
      return if bytes > @budget
      @checkpoints.shift while !@checkpoints.empty? &&
        (@checkpoints.size >= MAX_CHECKPOINTS || (@checkpoints.size+1)*bytes + parked_bytes > @budget)
      trim_parked(@session_limit-1, (@checkpoints.size+1)*bytes)
      @checkpoints[position] = [@target.snapshot,@drafter&.snapshot]
    end
  end
end

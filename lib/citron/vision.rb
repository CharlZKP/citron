require 'digest'
require 'etc'
require_relative 'native'

module Citron
  # Image input for Qwen4 (llama.cpp's mtmd encoder and projector on the CPU).
  #
  # An image becomes one prompt token per projected patch. Each such token gets
  # a virtual ID, VIRTUAL_BASE + tag * TAG_SPAN + index, where the tag is fixed
  # per distinct image for the server's lifetime: prompt caching compares IDs,
  # so the same image reuses the cache and a different one does not. Before
  # the device sees them, virtual IDs become the image token ID (which also
  # drives the PLE n-gram hash, as in llama.cpp) and the embedding row is the
  # projector's output instead of the token embedding.
  #
  # Positions follow interleaved M-RoPE: an image starting at position p
  # gives its token at (row, column) the positions (p, p + row, p + column),
  # and the text after it continues at p + max(rows, columns). Text tokens
  # carry the same position on all three axes. KV rows stay indexed by token,
  # and causal order inside the image is raster order, as in llama.cpp.
  module Vision
    VIRTUAL_BASE = 1 << 30
    TAG_SPAN = 1 << 16
    KEEP_IMAGES = Integer(ENV.fetch('CITRON_VISION_KEEP', '64'))

    Image = Struct.new(:tag, :rows, :offsets, :n_pos, :tokens, :row_bytes) do
      def ids = (0...tokens).map { |i| VIRTUAL_BASE + tag * TAG_SPAN + i }
      def row(i) = rows.byteslice(i * row_bytes, row_bytes)
      def offset(i) = offsets.byteslice(i * 8, 8).unpack('l<2')
    end

    @images = {}
    @tags = {}
    @lock = Mutex.new

    class << self
      def virtual?(id) = id >= VIRTUAL_BASE
      def real_ids(ids, image_token) = ids.map { |id| id >= VIRTUAL_BASE ? image_token : id }

      def lookup(id)
        tag, index = (id - VIRTUAL_BASE).divmod(TAG_SPAN)
        image = @lock.synchronize { @images[tag] }
        raise ArgumentError, 'image is no longer cached; send it again' unless image
        [image, index]
      end

      # Encodes once per distinct image and keeps the most recent ones.
      def encode(context, bytes, width)
        digest = Digest::SHA256.digest(bytes)
        @lock.synchronize do
          tag = @tags[digest]
          if tag && (image = @images.delete(tag))
            return @images[tag] = image
          end
        end
        rows, offsets, n_pos = Vision.encode_native(context, bytes, width)
        @lock.synchronize do
          tag = (@tags[digest] ||= @tags.size)
          raise ArgumentError, 'too many distinct images for this server run' if tag >= (1 << 30) / TAG_SPAN
          tokens = offsets.bytesize / 8
          raise ArgumentError, 'image has too many tokens' if tokens >= TAG_SPAN
          @images[tag] = Image.new(tag, rows, offsets, n_pos, tokens, width * 4)
          @images.shift while @images.size > KEEP_IMAGES
          @images[tag]
        end
      end

      # The (t, h, w) position of every prompt token, or nil for text only.
      def plan(ids)
        return nil unless ids.any? { |id| id >= VIRTUAL_BASE }
        t = Array.new(ids.size); h = Array.new(ids.size); w = Array.new(ids.size)
        position = i = 0
        while i < ids.size
          id = ids[i]
          if id >= VIRTUAL_BASE
            image, index = lookup(id)
            raise ArgumentError, 'image tokens must start at index zero' unless index.zero?
            image.tokens.times do |k|
              raise ArgumentError, 'incomplete image token run' unless ids[i+k] == id+k
              y, x = image.offset(k)
              t[i+k] = position; h[i+k] = position + y; w[i+k] = position + x
            end
            i += image.tokens
            position += image.n_pos
          else
            t[i] = h[i] = w[i] = position
            position += 1
            i += 1
          end
        end
        RopePlan.new(t, h, w, position)
      end

      # Six words per token: its own (t, h, w) and those of the first member
      # of the indexer pool ending at it (the token three positions back).
      def rope_rows(plan, first, count)
        words = []
        (first...first+count).each do |c|
          if plan
            words.push(*plan.at(c))
            c >= 3 ? words.push(*plan.at(c-3)) : words.push(0, 0, 0)
          else
            back = c >= 3 ? c-3 : 0
            words.push(c, c, c, back, back, back)
          end
        end
        words.pack('L<*')
      end
    end

    RopePlan = Struct.new(:t, :h, :w, :next_position) do
      def at(cell)
        return [t[cell], h[cell], w[cell]] if cell < t.size
        p = next_position + cell - t.size
        [p, p, p]
      end
    end

    class Encoder
      attr_reader :width

      def initialize(path, vocab, width, threads: Integer(ENV.fetch('CITRON_VISION_THREADS', [Etc.nprocessors/2, 1].max.to_s)))
        @context = Vision.open_native(path, vocab, threads)
        @width = width
        @busy = Mutex.new
      end

      # mtmd keeps one output buffer per context: encode one image at a time.
      def encode(bytes) = @busy.synchronize { Vision.encode(@context, bytes, @width) }

      def close
        Vision.close_native(@context) if @context
        @context = nil
      end
    end
  end
end

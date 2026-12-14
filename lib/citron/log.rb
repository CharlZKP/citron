module Citron
  # Server console lines in llama-server's format: a blue M.SS.mmm.uuu clock,
  # a green I (magenta W, red E) and "area function: message", with colors
  # only on a terminal. CITRON_LOG_COLORS=0/1 overrides the terminal check.
  module Log
    START = Process.clock_gettime(Process::CLOCK_MONOTONIC, :microsecond)
    LEVELS = {info: ["\e[32m", 'I'], warn: ["\e[35m", 'W'], error: ["\e[31m", 'E']}.freeze
    MUTEX = Mutex.new

    module_function

    def colors?
      setting = ENV['CITRON_LOG_COLORS']
      return setting != '0' if setting && !setting.empty?
      $stderr.tty?
    end

    def info(area, function, message) = line(:info, area, function, message)
    def warn(area, function, message) = line(:warn, area, function, message)
    def error(area, function, message) = line(:error, area, function, message)

    # Mimics llama.cpp's "srv  load_model:" layout: a 4-wide area and a
    # 12-wide function name, right-aligned.
    def line(level, area, function, message)
      us = Process.clock_gettime(Process::CLOCK_MONOTONIC, :microsecond) - START
      clock = format('%d.%02d.%03d.%03d', us / 60_000_000, us / 1_000_000 % 60, us / 1000 % 1000, us % 1000)
      color, letter = LEVELS.fetch(level)
      head = format('%-4s %12s: ', area, function.to_s[0, 12])
      text = if colors?
        reset = level == :info ? '' : "\e[0m"
        "\e[34m#{clock}\e[0m #{color}#{letter} #{level == :info ? "\e[0m" : ''}#{head}#{message}#{reset}"
      else
        "#{clock} #{letter} #{head}#{message}"
      end
      MUTEX.synchronize { $stderr.puts(text) }
    end

    def slot(function, task, message, level: :info)
      line(level, 'slot', function, format('id  0 | task %d | %s', task, message))
    end

    # The four print_timing lines llama-server writes after each request.
    def timings(task, stats, draft = nil)
      prompt_n, prompt_ms = stats[:prompt_n], stats[:prompt_ms]
      decode_n, decode_ms = stats[:predicted_n], stats[:predicted_ms]
      per = ->(ms, n) { n.positive? ? ms / n : 0.0 }
      slot('print_timing', task, format('prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)',
                                        prompt_ms, prompt_n, per.(prompt_ms, prompt_n), stats[:prompt_per_second]))
      slot('print_timing', task, format('       eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)',
                                        decode_ms, decode_n, stats[:predicted_per_token_ms], stats[:predicted_per_second]))
      slot('print_timing', task, format('      total time = %10.2f ms / %5d tokens', prompt_ms + decode_ms, prompt_n + decode_n))
      slot('print_timing', task, format('    cached tokens = %10d', stats[:cache_n])) if stats[:cache_n].to_i.positive?
      return unless draft && draft[:proposed].positive?
      slot('print_timing', task, format('draft acceptance = %0.5f (%5d accepted / %5d generated), mean len = %5.2f',
                                        draft[:accepted].fdiv(draft[:proposed]), draft[:accepted], draft[:proposed],
                                        draft[:rounds].positive? ? 1 + draft[:accepted].fdiv(draft[:rounds]) : 1.0))
    end
  end
end

module Citron
  KV_FORMATS = {'q8'=>[false,false], 'k8v4'=>[false,true], 'q4'=>[true,true]}.freeze

  # [K in Q4, V in Q4] for the Qwen4 attention cache, from CITRON_KV (set by
  # --kv-cache). The native side reads the same variable for its shader constants.
  def self.kv_format
    KV_FORMATS.fetch(ENV.fetch('CITRON_KV','q8')) { raise ArgumentError, "CITRON_KV must be one of #{KV_FORMATS.keys.join(', ')}" }
  end
end

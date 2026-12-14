# Builds merge-lora against the ggml that Citron already compiled (rake native).
ROOT = ../..
GGML = $(ROOT)/deps/llama.cpp/ggml
LIBS = $(ROOT)/build/citron-native/llama/ggml/src
OUT = $(ROOT)/build/merge-lora
$(OUT): merge_lora.c
	$(CC) -O2 -fopenmp -Wall -Wextra -I$(GGML)/include $< -o $@ $(LIBS)/libggml-base.a -lstdc++ -lm -lpthread
.PHONY: clean
clean:
	rm -f $(OUT)

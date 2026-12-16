# Builds and runs the cooperative-matrix layout probe: make -C diagnostics/coopmat-layout
BUILD ?= ../../build/coopmat-layout
VULKAN_LIB ?= $(if $(findstring _NT,$(shell uname -s)),-lvulkan-1,-lvulkan) # WINPORT
run: $(BUILD)/probe $(BUILD)/probe.spv
	$(BUILD)/probe $(BUILD)/probe.spv
$(BUILD)/probe: probe.c
	mkdir -p $(BUILD) && $(CC) -O1 -Wall -o $@ $< $(VULKAN_LIB)
$(BUILD)/probe.spv: probe.comp
	mkdir -p $(BUILD) && glslc --target-env=vulkan1.3 -fshader-stage=compute $< -o $@
.PHONY: run

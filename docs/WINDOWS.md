# Citron on Windows

Citron builds and runs natively on Windows 11 with AMD's Vulkan driver (Adrenalin / PRO). This does not use RADV, WSL or ROCm/HIP.
It was tested on an RDNA4 (gfx1201) Radeon. RDNA3 should work as well, because GPU detection and the cooperative-matrix layout selection are the same as on Linux.

## Requirements

- An RDNA3 or RDNA4 Radeon with a current AMD driver. Check the cooperative-matrix layout with the probe below.
- [RubyInstaller](https://rubyinstaller.org/) **with DevKit** (Ruby 3.4, x64). It brings MSYS2 with the UCRT64 toolchain.
- These MSYS2 packages, installed from the RubyInstaller MSYS2 shell:

  ```sh
  pacman -S --needed make mingw-w64-ucrt-x86_64-{cmake,ninja,vulkan-headers,vulkan-loader,shaderc}
  gem install webrick
  ```

## Build

Run every command through `tools/windows/msys.sh`. It opens RubyInstaller's UCRT64 shell in the repository, so Git Bash, Strawberry Perl and other copies of MSYS2 cannot get mixed into the build. Set `RUBY_ROOT` if Ruby is installed somewhere other than `C:/Ruby34-x64`.

```sh
git submodule update --init --depth 1
tools/windows/msys.sh 'rake'                               # native extension, shaders, chat UI
tools/windows/msys.sh 'make -C diagnostics/coopmat-layout' # should print layout: gfx11 or gfx12
```

## Run

```sh
tools/windows/msys.sh "ruby bin/citron --model 'D:\models\Qwen4-...-00001-of-00002.gguf' < prompt.txt"
tools/windows/msys.sh "ruby bin/citron --listen --model 'D:\models\Qwen4-...-00001-of-00002.gguf'"
```

Use Windows-style model paths inside the quotes.

## Windows-specific behaviour

| Setting | Default | Effect |
| --- | --- | --- |
| `CITRON_RESIDENT_ROWS` | `1` on Windows | Copies the token embedding and PLE n-gram tables into private RAM at load time. `0` reads them from a file mapping. |

Each decoded token reads PLE rows from random places in a table of about 11–15 GB. With a file mapping, Windows sends these reads to the disk whenever its file cache cannot hold the model. On a hard disk this dropped decode from about 110 to about 17 tok/s. Keeping the rows resident costs host RAM about equal to the size of the table. Free RAM can run low while the model loads, so close other large programs on a machine with 48 GB or less.

Throughput measured with a Q5_K_M Qwen4-35B-A3B on RDNA4: about 25 GiB VRAM, 100–120 tok/s decode.

## Notes

- Windows changes are tagged `WINPORT` in the source.
- `test/server_test.rb` and `test/prompt_cache_test.rb` fail on every platform. Their test doubles don't set fields that recent commits added (`@task`, `rope_plan=`).
- Load time is limited by the disk, because the whole model is read once.

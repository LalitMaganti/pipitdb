#!/bin/sh
# Sums section sizes rather than file size, which includes page padding.
# .relro_padding is page padding too, as a section.
#
# Checks `kernel` (kernel alone) and `core` (kernel + PipeSQL + Parquet)
# against budgets in `dev-crates/pipitdb-bench/sizes`, and reports `full`
# (every `no_std` feature).
set -eu
target=$1

# On Linux, relative relocations are packed, as an embedder that can (glibc
# 2.36, Android API 28 and up) would: otherwise each pointer in a table of
# functions costs a 24-byte relocation, which hides what the code costs.
# Linked with the toolchain's lld, as GNU ld packs them only on x86_64.
case $target in
  *-linux-*)
    host=$(rustc -vV | awk '/^host:/ { print $2 }')
    lld="$(rustc --print sysroot)/lib/rustlib/$host/bin/gcc-ld"
    link="-C link-arg=-B$lld -C link-arg=-fuse-ld=lld -C link-arg=-Wl,-z,pack-relative-relocs"
    ;;
  *) link= ;;
esac

llvm_size=$(find "$(rustc --print sysroot)" -name llvm-size -type f | head -n 1)

measure() {
  tier=$1
  example=$2
  features=$3
  check_budget=$4

  # shellcheck disable=SC2086 # $link is flags, split on purpose.
  cargo rustc -q --release --target "$target" -p pipitdb-bench --example "$example" --no-default-features --features "$features" -- $link
  case $target in
    wasm32-*)
      file="$example.opt.wasm"
      wasm-opt -Oz --all-features "target/$target/release/examples/$example.wasm" -o "target/$target/release/examples/$file"
      ;;
    *) file="lib$example.so" ;;
  esac

  sections=$("$llvm_size" -A "target/$target/release/examples/$file")
  size=$(echo "$sections" | awk 'NR > 2 && $1 != "Total" && $1 != ".relro_padding" { s += $2 } END { print s }')

  if [ "$check_budget" = yes ]; then
    budget=$(awk -v target="$target" -v tier="$tier" '$1 == target && $2 == tier { print $3 }' dev-crates/pipitdb-bench/sizes)
    echo "$target ($tier): $size bytes (budget: $budget)"
    if [ "$size" -gt "$budget" ]; then
      echo "$sections"
      exit 1
    fi
  else
    echo "$target ($tier): $size bytes"
  fi
}

measure kernel size_kernel size yes
measure core size size yes
measure full size size,full no

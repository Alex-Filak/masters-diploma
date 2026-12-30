#!/usr/bin/env bash
set -eu
cd data/unseen-sources/stage
url=https://huggingface.co/datasets
get_file() {
  test -s "$2" && return 0
  curl -fsSL --retry 3 --connect-timeout 20 --max-time 700 "$url/$1" -o "$2.part"
  mv "$2.part" "$2"
}
case "$1" in
gen*) get_file "TheKernel01/Tiny-GenImage/resolve/89c4fe9efd0ebc7ce5c7641ef57d578ccd639c69/data/validation-0000${1#gen}-of-00004.parquet" "$1.parquet" ;;
wiki|insight) get_file "OpenRL/DeepFakeFace/resolve/eb2a54fbf2567790bd3dc61d09fdaade6bb6c31c/$1.zip" "$1.zip" ;;
esac

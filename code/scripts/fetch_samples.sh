#!/usr/bin/env bash
# Download the Open-H UCB debridement episodes (NVIDIA PhysicalAI-Robotics-Open-H-Embodiment, CC-BY-4.0) that the
# goldens and the device tests use: test-split episodes 560-565 (left camera video + state parquet) and the dataset
# metadata, at a pinned revision, sha256-checked into ${GR00T_H_DATA:-./data}/open-h. The shipped sample in
# code/tt_gr00t_h/samples needs no download.
set -euo pipefail
SUB="Surgical/ucberkeley/debridement_lerobot"
DEST="${GR00T_H_DATA:-./data}/open-h/$SUB"
REPO="https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Open-H-Embodiment/resolve/e29dda7cabf2a2626634c7822db27695553ae523/$SUB"

sha256() { if command -v sha256sum > /dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }

fetch() {  # fetch <path under the subset> <sha256>
  local rel="$1" sum="$2"
  mkdir -p "$(dirname "$DEST/$rel")"
  if [ -f "$DEST/$rel" ] && [ "$(sha256 "$DEST/$rel")" = "$sum" ]; then
    echo "ok      $rel"; return
  fi
  curl -fL --retry 3 ${HF_TOKEN:+-H "Authorization: Bearer $HF_TOKEN"} -o "$DEST/$rel.part" "$REPO/$rel"
  [ "$(sha256 "$DEST/$rel.part")" = "$sum" ] || { echo "sha256 mismatch: $rel" >&2; rm -f "$DEST/$rel.part"; exit 1; }
  mv "$DEST/$rel.part" "$DEST/$rel"; echo "fetched $rel"
}

fetch meta/info.json 4c0a4d9f74aae483b5ffec54d6c512d640c8dee5e11ade800578cdee1a5fc011
fetch meta/modality.json e391d5a41bdfd96a3e98bf4d40a39409ed3709cac0537eb12a4ca59cff4790b4
fetch meta/tasks.jsonl fe02e41a66a7c41e50cabdd3d9b5c801b3a82652d93831940a66bcaa401f8801
V=videos/chunk-000/observation.images.left
fetch data/chunk-000/episode_000560.parquet a84482e789b174453bb3c8c25cd1eb2a29ed84cd853be999e5105481693ce7a8
fetch $V/episode_000560.mp4 ed76f360f736eeb12936809878c2d65a7c25f858f591e29835e8743d7fd8d772
fetch data/chunk-000/episode_000561.parquet b3bc1bfa4b74714d723a8b2f83f6ca8629a45e5865734572a96cc6ee93fd7a10
fetch $V/episode_000561.mp4 8046b64770de38654682b5f801e5cd7bb4c6625d4fcfaf02b0b30e51c8488603
fetch data/chunk-000/episode_000562.parquet e00501b70140843a292651807435b81b8e0cfbd924c44b7eea1430c9342b2dd9
fetch $V/episode_000562.mp4 0536f5be50061dcebbc9ead9e1c92e80b72272f961677b26ec786c51c58b6a9b
fetch data/chunk-000/episode_000563.parquet cfc5c260ade45377f4ff9658a217b1d5aa5ec3a150adfcd5fea3ce7f79f98aca
fetch $V/episode_000563.mp4 3457e5e7825df5e2cbf86cce3e5e79d51db4dcd48b47caba2460978bb43aaaf7
fetch data/chunk-000/episode_000564.parquet 8f73747e7e2bf5b93bfb2f0315f2711b820d5fde4fd1ac07b4e83cd0a4c9c799
fetch $V/episode_000564.mp4 ec6658931d6e9c435ac2403ee624208845380874015200bb35c6237cd2287284
fetch data/chunk-000/episode_000565.parquet b2bcaba4898b189ed34e5a69f781f3b518a7007561536f60d0d44c8a2200c55f
fetch $V/episode_000565.mp4 427cbaecb99f123c3c809bbc801cc58f04f72b70d82f93b0f8e76e520ca3f0b9

echo "episodes in $DEST"

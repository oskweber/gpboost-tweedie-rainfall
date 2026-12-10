#!/bin/sh
# Builds the harness once per GPBoost version. headers/ holds include/GPBoost/tweedie_utils.h and DF_utils.h of
#   v180:     GPBoost 1.8.0 (identical to the parent of commit d8537fa, before PR #188)
#   v188:     commit d5345ee (merge of PR #188)
#   vf5fccf9: commit f5fccf9 (dispersion-model form; unchanged in master since)
# and headers/DF_utils.cpp is src/GPBoost/DF_utils.cpp, which is the same in all three.
# These files are copied unchanged from GPBoost (https://github.com/fabsig/GPBoost, Apache License 2.0);
# headers/stub/ only provides the CHECK macro that DF_utils.cpp needs.
set -e
cd "$(dirname "$0")"
for v in "v180 0" "v188 1" "vf5fccf9 2"; do
  set -- $v
  g++ -O2 -std=c++17 -fPIC -shared -DTW_VERSION=$2 -Iheaders/$1 -Iheaders/stub tweedie_harness.cpp headers/DF_utils.cpp -o libtweedie_$1.so
done

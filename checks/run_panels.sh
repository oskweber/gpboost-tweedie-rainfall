cd "$(dirname "$0")/.."
for k in meteoswiss_daily:0.05 noaa_florida:0.127 noaa_pacific_nw:0.127 noaa_arizona:0.127 dwd_germany:0.05; do
 key=${k%%:*}; cut=${k##*:}
 for sc in scattered_standard scattered_sparse spatial_gap_standard spatial_gap_sparse; do
  echo "== $key $sc"
  python checks/pooling_and_recorded_zero.py $PWD $key $sc 0 $cut 2>&1 | grep -v -i warn
 done
done
echo ALLDONE

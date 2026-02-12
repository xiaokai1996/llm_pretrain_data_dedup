set -e
python3 scripts/make_suffix_array.py $1
mkdir -p /tmp/cache
rm -f /tmp/cache/dups_$(basename $1)_* /tmp/cache/sizes_$(basename $1)_*
cargo run --release self-similar --data-file $1 --length-threshold $3 --cache-dir /tmp/cache --num-threads $4
cargo run --release collect --data-file $1 --cache-dir /tmp/cache --length-threshold $3 > /tmp/drop_tokens_file
python3 scripts/finish_single_file.py $1 /tmp/drop_tokens_file $2

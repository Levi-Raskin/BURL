#!/bin/bash
./BURL/BURL/build/burl \
    -i "BURL/examples/great_ape_perikymata.csv" \
    -it "BURL/examples/great_ape_tree.txt" \
    -o "BURL/examples/example_output" \
    -n 100000 \
    -p 1000 \
    -s 100 \
    -nt 10
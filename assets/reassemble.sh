#!/bin/bash
# Reassemble and decompress the split H-field CSV files.
# Run from the assets/ directory.
set -e

echo "Reassembling capacitor_sweep/hfield.csv..."
cat capacitor_sweep/hfield.csv.gz.* | gunzip > capacitor_sweep/hfield.csv
echo "  Done ($(du -h capacitor_sweep/hfield.csv | cut -f1))"

echo "Reassembling geometry_sweep/hfield.csv..."
cat geometry_sweep/hfield.csv.gz.* | gunzip > geometry_sweep/hfield.csv
echo "  Done ($(du -h geometry_sweep/hfield.csv | cut -f1))"

echo "All files reassembled."

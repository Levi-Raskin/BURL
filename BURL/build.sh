rm -rf build
mkdir build && cd build
cmake .. "$@"
make -j$(nproc 2>/dev/null || sysctl -n hw.ncpu)
cd ../

cmake_minimum_required(VERSION 3.16)
project(station_rade C)
include(FetchContent)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(OPUS_DRED ON CACHE BOOL "" FORCE)
set(OPUS_BUILD_PROGRAMS OFF CACHE BOOL "" FORCE)
set(OPUS_BUILD_TESTING OFF CACHE BOOL "" FORCE)
FetchContent_Declare(opus
    URL https://downloads.xiph.org/releases/opus/opus-1.6.1.tar.gz
    URL_HASH SHA256=6ffcb593207be92584df15b32466ed64bbec99109f007c82205f0194572411a1
)
FetchContent_MakeAvailable(opus)
add_library(station_rade SHARED station_rade.c)
target_include_directories(station_rade PRIVATE "${opus_SOURCE_DIR}/dnn"
    "${opus_SOURCE_DIR}/include" "${opus_SOURCE_DIR}/celt")
target_link_libraries(station_rade PRIVATE opus)
install(TARGETS station_rade RUNTIME DESTINATION . LIBRARY DESTINATION .)
install(FILES "${opus_SOURCE_DIR}/COPYING" DESTINATION . RENAME opus-COPYING.txt)

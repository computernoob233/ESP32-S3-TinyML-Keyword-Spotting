# For more information about build system see
# https://docs.espressif.com/projects/esp-idf/en/latest/api-guides/build-system.html
# The following five lines of boilerplate have to be in your project's
# CMakeLists in this exact order for cmake to work correctly
cmake_minimum_required(VERSION 3.16)

set(PROJECT_VER "2.1.0")

# Add this line to disable the specific warning
add_compile_options(-Wno-missing-field-initializers)

# IDF 5.4 stores an absolute path for the patched local component.
# Expand it here so this source snapshot works in another directory.
if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/dependencies.lock")
    set(G15_GFX_PATH "${CMAKE_CURRENT_SOURCE_DIR}/components/espressif2022__esp_emote_gfx")
    configure_file("${CMAKE_CURRENT_SOURCE_DIR}/dependencies.lock.in"
                   "${CMAKE_CURRENT_SOURCE_DIR}/dependencies.lock" @ONLY)
endif()

include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(xiaozhi)


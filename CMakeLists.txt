cmake_minimum_required(VERSION 3.20)
project(FilmStabilizer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")

# --- OpenCV (static, built into external/opencv-install) --------------------
set(OpenCV_STATIC ON)
find_package(OpenCV REQUIRED COMPONENTS core imgproc video calib3d
             PATHS "${CMAKE_SOURCE_DIR}/external/opencv-install" NO_DEFAULT_PATH)

# --- OpenFX support library --------------------------------------------------
set(OFX_ROOT "${CMAKE_SOURCE_DIR}/external/openfx")
file(GLOB OFX_SUPPORT_SRC "${OFX_ROOT}/Support/Library/*.cpp")
add_library(OfxSupport STATIC ${OFX_SUPPORT_SRC})
target_include_directories(OfxSupport PUBLIC "${OFX_ROOT}/include" "${OFX_ROOT}/Support/include")
target_compile_definitions(OfxSupport PUBLIC NOMINMAX _CRT_SECURE_NO_WARNINGS)
if(MSVC)
  target_compile_options(OfxSupport PRIVATE /W0)
endif()

# --- stabilizer core (no OFX) ------------------------------------------------
add_library(fscore STATIC src/core/stab_core.cpp src/core/stab_core.h)
target_include_directories(fscore PUBLIC src/core ${OpenCV_INCLUDE_DIRS})
target_link_libraries(fscore PUBLIC ${OpenCV_LIBS})
if(MSVC)
  target_compile_options(fscore PRIVATE /W4 /permissive- /wd4244 /wd4267)
endif()

# --- command-line test harness ----------------------------------------------
add_executable(fs_cli src/cli/fs_cli.cpp)
target_link_libraries(fs_cli PRIVATE fscore)

# --- the OFX plugin ------------------------------------------------------------
add_library(FilmStabilizer MODULE src/ofx/film_stabilizer_ofx.cpp)
target_link_libraries(FilmStabilizer PRIVATE fscore OfxSupport)
set_target_properties(FilmStabilizer PROPERTIES SUFFIX ".ofx" PREFIX "")
if(MSVC)
  target_compile_options(FilmStabilizer PRIVATE /W4 /permissive- /wd4244 /wd4267 /wd4100)
endif()

# Lay out the OFX bundle: FilmStabilizer.ofx.bundle/Contents/Win64/FilmStabilizer.ofx
set(BUNDLE_DIR "${CMAKE_BINARY_DIR}/bundle/FilmStabilizer.ofx.bundle")
add_custom_command(TARGET FilmStabilizer POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E make_directory "${BUNDLE_DIR}/Contents/Win64"
  COMMAND ${CMAKE_COMMAND} -E copy "$<TARGET_FILE:FilmStabilizer>" "${BUNDLE_DIR}/Contents/Win64/"
  COMMENT "Assembling OFX bundle")

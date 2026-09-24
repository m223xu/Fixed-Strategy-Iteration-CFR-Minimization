cmake_minimum_required(VERSION 3.20)

project(FSICFR VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(${PROJECT_NAME}
    src/main.cpp
)

target_compile_features(${PROJECT_NAME} PRIVATE cxx_std_17)

add_executable(dudo3
    src/dudo3.cpp
)

target_compile_features(dudo3 PRIVATE cxx_std_17)

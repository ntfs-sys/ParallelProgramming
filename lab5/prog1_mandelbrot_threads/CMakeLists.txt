find_package(Threads REQUIRED)

add_executable(lab5_prog1 main.cpp mandelbrot.cpp)
target_compile_features(lab5_prog1 PRIVATE cxx_std_20)
target_link_libraries(lab5_prog1 PRIVATE Threads::Threads)

# Обычный C++ без модулей: корневой CMAKE_CXX_MODULE_STD для этой цели не нужен
set_target_properties(lab5_prog1 PROPERTIES CXX_MODULE_STD OFF)

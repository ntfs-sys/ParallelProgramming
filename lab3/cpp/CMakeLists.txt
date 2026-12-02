find_package(MPI REQUIRED COMPONENTS CXX)

add_executable(lab3 main.cpp)
target_compile_features(lab3 PRIVATE cxx_std_17)
target_link_libraries(lab3 PRIVATE MPI::MPI_CXX)

# Обычный C++17 без модулей: корневой CMAKE_CXX_MODULE_STD здесь не нужен
set_target_properties(lab3 PROPERTIES CXX_MODULE_STD OFF CXX_STANDARD 17)

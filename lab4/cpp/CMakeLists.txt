add_executable(lab4_cuda main.cu)
target_compile_features(lab4_cuda PRIVATE cuda_std_20)

# Архитектуру берём у установленной видеокарты (CMake >= 3.24)
set_target_properties(lab4_cuda PROPERTIES
        CUDA_ARCHITECTURES native
        CXX_MODULE_STD OFF)   # корневой CMAKE_CXX_MODULE_STD для CUDA-цели не нужен

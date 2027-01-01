cmake_minimum_required(VERSION 3.20)
project(resnet18 LANGUAGES CXX)
set(ORT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime")
add_executable(resnet18 src/main.cpp)
target_compile_features(resnet18 PRIVATE cxx_std_17)
target_compile_definitions(resnet18 PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
target_include_directories(resnet18 SYSTEM PRIVATE "${ORT}/include")
target_link_libraries(resnet18 PRIVATE windowscodecs ole32)
if(MINGW)
  target_link_options(resnet18 PRIVATE -municode -static)
  target_link_libraries(resnet18 PRIVATE "${ORT}/lib/onnxruntime.dll")
else()
  target_link_libraries(resnet18 PRIVATE "${ORT}/lib/onnxruntime.lib")
endif()
file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
foreach(file IN ITEMS "${CMAKE_CURRENT_SOURCE_DIR}/run.cmd" "${CMAKE_CURRENT_SOURCE_DIR}/torchvision-LICENSE.txt" "${ORT}/LICENSE" "${ORT}/ThirdPartyNotices.txt" "${ORT}/lib/onnxruntime.dll" "${ORT}/lib/onnxruntime_providers_shared.dll"
    "${CMAKE_CURRENT_SOURCE_DIR}/labels.txt" "${CMAKE_CURRENT_SOURCE_DIR}/../images/test.jpg"
    "${CMAKE_CURRENT_SOURCE_DIR}/../models/onnx/resnet18.onnx"
    "${CMAKE_CURRENT_SOURCE_DIR}/../models/quantized/resnet18_int8.onnx")
  configure_file("${file}" "${CMAKE_BINARY_DIR}/bin/" COPYONLY)
endforeach()
set_target_properties(resnet18 PROPERTIES RUNTIME_OUTPUT_DIRECTORY "$<1:${CMAKE_BINARY_DIR}/bin>")
enable_testing()
add_test(NAME classify COMMAND resnet18)
set_tests_properties(classify PROPERTIES PASS_REGULAR_EXPRESSION "283 +Persian cat")



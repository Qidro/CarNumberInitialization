cmake_minimum_required(VERSION 3.9)

project(IRE_WAGON_EXAMPLE_1 CXX)
set(EXAMPLE_NAME ${PROJECT_NAME})
set(IRE_LIBRARY_NAME "intlab.wagon.ire.x64")
set(INTLAB_IRE_INSTALL_PATH $ENV{INTLAB_IRE_INSTALL_PATH_WAGON})

add_executable(${EXAMPLE_NAME} example_1.cpp)

# If this is the develop build as part or IRE build.
if (IRE_DEVELOP_BUID)
  # in develop build all dependecies are defined in the top-level "ire_examples" target
  target_link_libraries(${EXAMPLE_NAME} ire_examples)
  # leave Cmake if develop build
  return()
endif ()

# This is the user build.
# looking for DLL/SO and header
# ${IRE_LIBRARY_NAME} must be without 'lib' prefix lib
find_library(IRE_IMPL_LIB "${IRE_LIBRARY_NAME}"
  PATHS ${INTLAB_IRE_INSTALL_PATH} ENV INTLAB_IRE_INSTALL_PATH "/usr/local/intlab"
  # set search sub-directory
  PATH_SUFFIXES lib
  # search only inside INTLAB_IRE_INSTALL_PATH
  NO_DEFAULT_PATH
)

if(IRE_IMPL_LIB STREQUAL "IRE_IMPL_LIB-NOTFOUND")
  message(FATAL_ERROR "${IRE_LIBRARY_NAME} not found")
endif()

message(STATUS "${IRE_LIBRARY_NAME} is found at ${IRE_IMPL_LIB}")
get_filename_component(IRE_IMPL_LIB_PATH ${IRE_IMPL_LIB} DIRECTORY)

add_library(${IRE_LIBRARY_NAME} SHARED IMPORTED)
set_property(TARGET ${IRE_LIBRARY_NAME} PROPERTY IMPORTED_LOCATION ${IRE_IMPL_LIB})
set_property(TARGET ${IRE_LIBRARY_NAME} PROPERTY INTERFACE_INCLUDE_DIRECTORIES "${IRE_IMPL_LIB_PATH}/../include")
message(STATUS "target_link_libraries with ${EXAMPLE_NAME} PRIVATE ${IRE_LIBRARY_NAME}")
find_package(Qt5 ${Qt5_REQUIRED_VERSION} REQUIRED COMPONENTS
    Core
    Gui
    Widgets
    Network
)
target_link_libraries(${EXAMPLE_NAME} PRIVATE ${IRE_LIBRARY_NAME} Qt5::Core Qt5::Gui Qt5::Widgets Qt5::Network)
# path to samples
get_filename_component(PATH_TO_IRE_SAMPLES_VAR "${CMAKE_CURRENT_LIST_DIR}/../../samples" ABSOLUTE)
message(STATUS "Path to example samples set to ${PATH_TO_IRE_SAMPLES_VAR}")
target_compile_definitions(${EXAMPLE_NAME} PRIVATE PATH_TO_IRE_SAMPLES="${PATH_TO_IRE_SAMPLES_VAR}/")

# Request C++14 features (raw-strings)
target_compile_features(${EXAMPLE_NAME} PRIVATE cxx_std_14)
set(CMAKE_CXX_EXTENSIONS OFF) 
# Найти пакеты Qt

# Свяжите ваш проект с Qt5
#target_link_libraries(${PROJECT_NAME} Qt5::Core Qt5::Gui Qt5::Widgets)
target_compile_options(${EXAMPLE_NAME} PRIVATE
  $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:
      -Wall
      -Wcast-align
      -Wconversion
      -Wctor-dtor-privacy
      -Wextra
      -Wno-missing-braces
      -Wnon-virtual-dtor
      -Wold-style-cast
      -Woverloaded-virtual
      -Wpedantic
      -Wshadow
      -Wsign-conversion
  >
)

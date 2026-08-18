cmake_minimum_required(VERSION 4.3)
project(ExtremeLearningMachine)

set(CMAKE_CXX_STANDARD 23)

add_executable(ExtremeLearningMachine main.cpp
        math_vector.h
        matrix.h
        extreme_learning_machine.h
        extreme_learning_machine.cpp)

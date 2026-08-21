# Extreme Learning Machine

A from-scratch Extreme Learning Machine (ELM) implemented in modern C++23.

The network has a single hidden layer with randomly initialized (and fixed) input weights. Output weights are solved analytically using regularized least squares.

## Features

- Pure C++ implementation (no external ML libraries)
- Custom `matrix` and `math_vector` classes
- Sigmoid activation
- Ridge-regularized closed-form solution for the output weights
- Real-time terminal visualization of function approximation

## Build

```bash
mkdir build && cd build
cmake ..
cmake --build .
```

Requires a C++23 compiler.

## Run

```bash
./ExtremeLearningMachine
```

Press **Enter** to stop.

- Red `o` → true function (`sin(x)⁵`)
- Blue `x` → ELM prediction

The window slowly slides to the right. Every so often the network is reinitialized.

## Architecture

- Input size: 1
- Hidden neurons: 75
- Output size: 1
- Regularization: `λ = 1e-5`

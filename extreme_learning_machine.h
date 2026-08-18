//
// Created by cartercpp on 8/18/26.
//

#ifndef EXTREMELEARNINGMACHINE_EXTREME_LEARNING_MACHINE_H
#define EXTREMELEARNINGMACHINE_EXTREME_LEARNING_MACHINE_H

#include "math_vector.h"
#include "matrix.h"
#include <cstddef>

class extreme_learning_machine
{
public:

    // CONSTRUCTORS

    explicit extreme_learning_machine(std::size_t inputSize, std::size_t hiddenSize, std::size_t outputSize);

    // METHODS

    matrix<double> predict(const matrix<double>&) const;
    void fit(const matrix<double>&, const matrix<double>&);

private:

    static math_vector<double> Sigmoid(math_vector<double>);

    matrix<double> m_inputWeights,
                   m_hiddenWeights;
    math_vector<double> m_biases;

    std::size_t m_inputSize,
                m_hiddenSize,
                m_outputSize;
};

#endif //EXTREMELEARNINGMACHINE_EXTREME_LEARNING_MACHINE_H
#include "extreme_learning_machine.h"
#include "math_vector.h"
#include "matrix.h"
#include <random>
#include <cmath>
#include <cstddef>

math_vector<double> extreme_learning_machine::Sigmoid(math_vector<double> vec)
{
    for (std::size_t i = 0; i < vec.size(); ++i)
        vec[i] = 1 / (1 + std::exp(-vec[i]));

    return vec;
}

extreme_learning_machine::extreme_learning_machine(
    std::size_t inputSize,
    std::size_t hiddenSize,
    std::size_t outputSize
) : m_inputSize{inputSize}, m_hiddenSize{hiddenSize}, m_outputSize{outputSize},
    m_inputWeights(inputSize, hiddenSize, 0),
    m_hiddenWeights(hiddenSize, outputSize, 0),
    m_biases(hiddenSize, 0)
{
    // can be moved to fit:

    std::random_device rd;
    std::normal_distribution<double> weightDist(0, std::sqrt(2 / static_cast<double>(m_inputSize)));
    std::uniform_real_distribution<double> biasDist(-1, 1);

    for (std::size_t i = 0; i < m_inputSize; ++i)
        for (std::size_t i2 = 0; i2 < m_hiddenSize; ++i2)
            m_inputWeights[i][i2] = weightDist(rd);

    for (std::size_t i = 0; i < m_hiddenSize; ++i)
        m_biases[i] = biasDist(rd);

}

void extreme_learning_machine::fit(const matrix<double>& input, const matrix<double>& target)
{
    if (input.columns() != m_inputSize)
        throw std::invalid_argument{"The size of the inputs is wrong"};
    else if (target.columns() != m_outputSize)
        throw std::invalid_argument{"The size of the targets is wrong"};
    else if (input.rows() != target.rows())
        throw std::invalid_argument{"The # of inputs must match the # of targets"};

    matrix<double> H(input.rows(), m_hiddenSize, 0);
    for (std::size_t row = 0; row < input.rows(); ++row)
        H[row] = Sigmoid(m_inputWeights.transpose() * input[row] + m_biases);

    matrix<double> HtH = H.transpose() * H;
    constexpr double lambda = 1e-5;
    for (std::size_t i = 0; i < m_hiddenSize; ++i)
        HtH[i][i] += lambda;

    m_hiddenWeights = HtH.inverse() * (H.transpose() * target);
}

matrix<double> extreme_learning_machine::predict(const matrix<double>& input) const
{
    if (input.columns() != m_inputSize)
        throw std::invalid_argument{"The size of the inputs is wrong"};

    matrix<double> H(input.rows(), m_hiddenSize, 0);
    for (std::size_t row = 0; row < input.rows(); ++row)
        H[row] = Sigmoid(m_inputWeights.transpose() * input[row] + m_biases);

    return H * m_hiddenWeights;
}
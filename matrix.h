//
// Created by cartercpp on 8/18/26.
//

#ifndef EXTREMELEARNINGMACHINE_MATRIX_H
#define EXTREMELEARNINGMACHINE_MATRIX_H

#include <stdexcept>
#include <initializer_list>
#include <vector>
#include <algorithm>
#include <concepts>
#include <cstddef>
#include "math_vector.h"

template <typename ValueType> requires (std::integral<ValueType> || std::floating_point<ValueType>)
class matrix
{
public:

    // CONSTRUCTORS

    matrix()
        : m_rows(0), m_columns(0)
    {}

    explicit matrix(std::size_t rows, std::size_t columns, ValueType value = 0)
        : m_data(rows, math_vector<ValueType>(columns, value)), m_rows{rows}, m_columns{columns}
    {}

    matrix(std::initializer_list<math_vector<ValueType>> data)
        : m_data{data}, m_rows{data.size()}, m_columns{(data.size() > 0) ? (*data.begin()).size() : 0}
    {
        for (const auto& vec : data)
            if (vec.size() != m_columns)
                throw std::invalid_argument{"Each row in a matrix must have the same # of columns"};
    }

    // METHODS

    [[nodiscard]] std::size_t rows() const noexcept
    {
        return m_rows;
    }

    [[nodiscard]] std::size_t columns() const noexcept
    {
        return m_columns;
    }

    math_vector<ValueType>& operator[](std::size_t index)
    {
        if (index >= m_rows)
            throw std::out_of_range{"Out of bounds"};

        return m_data[index];
    }

    const math_vector<ValueType>& operator[](std::size_t index) const
    {
        if (index >= m_rows)
            throw std::out_of_range{"Out of bounds"};

        return m_data[index];
    }

    math_vector<ValueType> get_column(std::size_t column) const
    {
        if (column >= m_columns)
            throw std::out_of_range{"Out of bounds"};

        math_vector<ValueType> output(m_rows, 0);
        for (std::size_t row = 0; row < m_rows; ++row)
            output[row] = m_data[row][column];

        return output;
    }

    [[nodiscard]] matrix transpose() const
    {
        matrix<ValueType> output(m_columns, m_rows, 0);
        for (std::size_t column = 0; column < m_columns; ++column)
            output[column] = get_column(column);

        return output;
    }

    // Gauss-Jordan elimination with partial pivoting
    // Returns the inverse of this square matrix. Throws if singular or non-square.
    [[nodiscard]] matrix inverse() const requires std::floating_point<ValueType>
    {
        if (m_rows != m_columns)
            throw std::invalid_argument{"Matrix must be square to compute inverse"};

        // Augmented matrix [A | I]
        matrix aug(m_rows, 2 * m_columns, ValueType{0});
        for (std::size_t i = 0; i < m_rows; ++i)
        {
            for (std::size_t j = 0; j < m_columns; ++j)
                aug[i][j] = m_data[i][j];
            aug[i][m_columns + i] = ValueType{1};
        }

        // Forward elimination + back substitution via Gauss-Jordan
        for (std::size_t col = 0; col < m_columns; ++col)
        {
            // Partial pivoting: find row with largest absolute value in this column
            std::size_t pivot_row = col;
            ValueType max_abs = std::abs(aug[col][col]);
            for (std::size_t row = col + 1; row < m_rows; ++row)
            {
                ValueType abs_val = std::abs(aug[row][col]);
                if (abs_val > max_abs)
                {
                    max_abs = abs_val;
                    pivot_row = row;
                }
            }

            if (max_abs == ValueType{0})
                throw std::runtime_error{"Matrix is singular (or nearly singular) and cannot be inverted"};

            // Swap rows if needed
            if (pivot_row != col)
                std::swap(aug[col], aug[pivot_row]);

            // Scale the pivot row so that pivot becomes 1
            ValueType pivot = aug[col][col];
            for (std::size_t j = 0; j < aug.columns(); ++j)
                aug[col][j] /= pivot;

            // Eliminate the column in all other rows
            for (std::size_t row = 0; row < m_rows; ++row)
            {
                if (row == col)
                    continue;
                ValueType factor = aug[row][col];
                for (std::size_t j = 0; j < aug.columns(); ++j)
                    aug[row][j] -= factor * aug[col][j];
            }
        }

        // Extract the right half (the inverse)
        matrix inv(m_rows, m_columns, ValueType{0});
        for (std::size_t i = 0; i < m_rows; ++i)
            for (std::size_t j = 0; j < m_columns; ++j)
                inv[i][j] = aug[i][m_columns + j];

        return inv;
    }

    void append_row(const math_vector<ValueType>& vec)
    {
        if ((m_rows != 0) && (vec.size() != m_columns))
            throw std::invalid_argument{"Each row in a matrix must have the same # of columns"};
        else if (m_rows == 0)
            m_columns = vec.size();

        m_data.push_back(vec);
        ++m_rows;
    }

    matrix& operator*=(ValueType scalar)
    {
        std::for_each(m_data.begin(), m_data.end(), [scalar](math_vector<ValueType>& rowRef){rowRef *= scalar;});
        return *this;
    }

    matrix& operator/=(ValueType scalar)
    {
        std::for_each(m_data.begin(), m_data.end(), [scalar](math_vector<ValueType>& rowRef){rowRef /= scalar;});
        return *this;
    }

    matrix& operator+=(const matrix& other)
    {
        if ((m_rows != other.rows()) || (m_columns != other.columns()))
            throw std::invalid_argument{"Cannot add 2 matrices of different dimensions"};

        for (std::size_t row = 0; row < m_rows; ++row)
            m_data[row] += other[row];

        return *this;
    }

    matrix& operator-=(const matrix& other)
    {
        if ((m_rows != other.rows()) || (m_columns != other.columns()))
            throw std::invalid_argument{"Cannot subtract 2 matrices of different dimensions"};

        for (std::size_t row = 0; row < m_rows; ++row)
            m_data[row] -= other[row];

        return *this;
    }

private:

    std::vector<math_vector<ValueType>> m_data;
    std::size_t m_rows,
                m_columns;
};

template <typename ValueType>
bool operator==(const matrix<ValueType>& lArg, const matrix<ValueType>& rArg)
{
    if ((lArg.rows() != rArg.rows()) || (lArg.columns() != rArg.columns()))
        return false;

    for (std::size_t row = 0; row < lArg.rows(); ++row)
        if (lArg[row] != rArg[row])
            return false;

    return true;
}

template <typename ValueType>
bool operator!=(const matrix<ValueType>& lArg, const matrix<ValueType>& rArg)
{
    return !(lArg == rArg);
}

template <typename ValueType>
auto operator*(const matrix<ValueType>& lArg, const matrix<ValueType>& rArg)
{
    if (lArg.columns() != rArg.rows())
        throw std::invalid_argument{
            "In order to multiply matrices A and B, A must have as many columns as B has rows"
        };

    matrix<ValueType> output(lArg.rows(), rArg.columns(), 0);
    for (std::size_t row = 0; row < output.rows(); ++row)
        for (std::size_t column = 0; column < output.columns(); ++column)
            output[row][column] = lArg[row] * rArg.get_column(column);

    return output;
}

template <typename ValueType>
auto operator*(const matrix<ValueType>& mat, const math_vector<ValueType>& vec)
{
    if (mat.columns() != vec.size())
        throw std::invalid_argument{
            "In order to do matrix-vector multiplication, the matrix must have as many columns"
            " as the vector has elements"
        };

    math_vector<ValueType> output(mat.rows(), 0);
    for (std::size_t row = 0; row < mat.rows(); ++row)
        output[row] = mat[row] * vec;

    return output;
}

template <typename ValueType>
auto operator*(const math_vector<ValueType>& vec, const matrix<ValueType>& mat)
{
    if (vec.size() != mat.rows())
        throw std::invalid_argument{
            "In order to do vector-matrix multiplication, the vector must have as many elements"
            " as the matrix rows"
        };

    math_vector<ValueType> output(mat.columns(), 0);
    for (std::size_t column = 0; column < mat.columns(); ++column)
        output[column] = vec * mat.get_column(column);

    return output;
}

template <typename ValueType>
auto operator*(matrix<ValueType> mat, ValueType scalar)
{
    return mat *= scalar;
}

template <typename ValueType>
auto operator*(ValueType scalar, matrix<ValueType> mat)
{
    return mat *= scalar;
}

template <typename ValueType>
auto operator/(matrix<ValueType> mat, ValueType scalar)
{
    return mat /= scalar;
}

template <typename ValueType>
auto operator+(matrix<ValueType> lArg, const matrix<ValueType>& rArg)
{
    return lArg += rArg;
}

template <typename ValueType>
auto operator-(matrix<ValueType> lArg, const matrix<ValueType>& rArg)
{
    return lArg -= rArg;
}

#endif //EXTREMELEARNINGMACHINE_MATRIX_H
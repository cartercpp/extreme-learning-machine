#include <iostream>
#include <print>
#include <limits>
#include <algorithm>
#include <thread>
#include <stop_token>
#include <chrono>
#include <cmath>
#include "matrix.h"
#include "extreme_learning_machine.h"

int main()
{
    constexpr int rows = 80,
                  columns = 120;

    constexpr char realChar = 'o',
                   aiChar = 'x';

    double minX = 0,
           maxX = 3.14159;
    const double xIncrement = (maxX - minX) / (columns - 1);

    char grid[rows][columns];

    auto resetGrid = [&grid]()
    {
        for (int row = 0; row < rows; ++row)
            for (int column = 0; column < columns; ++column)
                grid[row][column] = ' ';
    };

    auto moveCursor = [](int row, int column)
    {
        std::print("\033[{};{}H", row + 1, column + 1);
    };

    auto changeColor = [](int red, int green, int blue)
    {
        std::print("\033[38;2;{};{};{}m", red, green, blue);
    };

    std::print("\033[?25l"); // cursor off
    std::print("\033[2J"); // clear screen

    extreme_learning_machine functionApproximator(1, 75, 1);
    int iter = 0;

    std::jthread thr{[&](std::stop_token st)
    {
        while (!st.stop_requested())
        {
            resetGrid();

            double minY = std::numeric_limits<double>::max(),
                   maxY = std::numeric_limits<double>::lowest();

            for (int column = 0; column < columns; ++column)
            {
                const double xValue = minX + xIncrement * column,
                             yValue = std::pow(std::sin(xValue), 5);

                minY = std::min(minY, yValue);
                maxY = std::max(maxY, yValue);
            }

            matrix<double> normInput(columns, 1, 0),
                           normTarget(columns, 1, 0);

            for (int column = 0; column < columns; ++column)
            {
                const double xValue = minX + xIncrement * column,
                             yValue = std::pow(std::sin(xValue), 5);

                const int row = rows - 1 - static_cast<int>((yValue - minY) / (maxY - minY) * (rows - 1));
                grid[row][column] = realChar;

                normInput[column][0] = (xValue - minX) / (maxX - minX);
                normTarget[column][0] = (yValue - minY) / (maxY - minY);
            }

            functionApproximator.fit(normInput, normTarget);

            const auto approximation = functionApproximator.predict(normInput);
            for (int column = 0; column < columns; ++column)
            {
                const double normY = approximation[column][0];

                if ((normY >= 0) && (normY <= 1))
                {
                    const int row = rows - 1 - static_cast<int>(normY * (rows - 1));
                    grid[row][column] = aiChar;
                }
            }

            moveCursor(0, 0);
            for (int row = 0; row < rows; ++row)
            {
                for (int column = 0; column < columns; ++column)
                {
                    switch (grid[row][column])
                    {
                        case aiChar:
                            changeColor(0, 0, 255);
                            break;
                        case realChar:
                            changeColor(255, 0, 0);
                            break;
                    }

                    std::print("{}", grid[row][column]);
                }

                std::println();
            }

            minX += xIncrement;
            maxX += xIncrement;
            ++iter;

            if (iter % (columns / 2) == 0)
                functionApproximator = extreme_learning_machine(1, 75, 1);

            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }};
    std::cin.get();

    std::print("\033[?25h"); // restore cursor
    std::print("\033[0m"); // restore color
}
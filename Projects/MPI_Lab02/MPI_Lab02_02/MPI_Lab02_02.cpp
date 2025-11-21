#include <iostream>
#include <omp.h>
#include <windows.h>

int main() {
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
    int X[15] = { 5, -2, 7, -3, 10, -1, 4, -6, 8, 9, -4, 11, -8, 6, -9 };

    double R1 = 0;   // середнє додатніх
    double R2 = 0;   // середнє від’ємних
    int count_pos = 0, count_neg = 0;

#pragma omp parallel sections num_threads(2)
    {
#pragma omp section
        {
            double sum_pos = 0;
            for (int i = 0; i < 15; i++) {
                if (X[i] > 0) {
                    sum_pos += X[i];
                    count_pos++;
                }
            }
            R1 = sum_pos / count_pos;
        }

#pragma omp section
        {
            double sum_neg = 0;
            for (int i = 0; i < 15; i++) {
                if (X[i] < 0) {
                    sum_neg += X[i];
                    count_neg++;
                }
            }
            R2 = sum_neg / count_neg;
        }
    }

    std::cout << u8"Середнє додатніх елементів R1 = " << R1 << std::endl;
    std::cout << u8"Середнє від’ємних елементів R2 = " << R2 << std::endl;

    if (R1 > R2)
        std::cout << u8"R1 більше за R2" << std::endl;
    else
        std::cout << u8"R2 більше за R1" << std::endl;

    return 0;
}

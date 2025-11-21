#include <iostream>
#include <omp.h>
#include <string>
#include <windows.h>

int main() {
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
    int threads;
    std::string name = u8"Єлизавета Мельничук";

    std::cout << u8"Введіть кількість потоків: ";
    std::cin >> threads;

    omp_set_num_threads(threads);

#pragma omp parallel
    {
        int id = omp_get_thread_num();

        if (id % 2 == 0) {
            printf(u8"Потік %d: Hello, OpenMP!\n", id);
        }
        else {
            printf(u8"Потік %d: %s\n", id, name.c_str());
        }
    }

    return 0;
}

#include <stdio.h>
#include <omp.h>

int main() {
    unsigned intervals;
    double h, Ik, x;

    printf("Enter intervals: ");
    scanf("%u", &intervals);

    h = 1.0 / intervals;
    Ik = 0;

#pragma omp parallel
    {
#pragma omp for private(x) reduction(+ : Ik)
        for (int j = 0; j < intervals; j++) {
            printf("thread N%d j=%d\n", omp_get_thread_num(), j);
            x = (j + 0.5) * h;
            Ik += 4.0 / (1 + x * x);
        }
    }

    Ik *= h;
    printf("value = %.10lf\n", Ik);

    return 0;
}

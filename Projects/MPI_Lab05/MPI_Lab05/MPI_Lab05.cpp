
#include <omp.h>
#include <array>
#include <vector>
#include <algorithm>
#include <iostream>
#include <random>
using namespace std;

struct CmpCounter {
    long long cnt = 0;
    inline bool less(int a, int b) { ++cnt; return a < b; }
} g;

static inline void cmpSwap_counted(int& x, int& y) {
    if (g.less(y, x)) std::swap(x, y);
}

//-------------------------------
// Режим 1: Адаптивний
//-------------------------------
// Це компактна реалізація оптимального дерева рішень для n=5 (distinct).
array<int, 5> sort5_adaptive_7(array<int, 5> v) {
    int& a = v[0], & b = v[1], & c = v[2], & d = v[3], & e = v[4];

    cmpSwap_counted(a, b);                
    cmpSwap_counted(c, d);                
    if (g.less(c, a)) {                  
        std::swap(a, c); std::swap(b, d);
    }
    cmpSwap_counted(b, d);               
    cmpSwap_counted(b, c);                
  
    if (g.less(e, c)) {                  
        if (g.less(e, a)) {             
            return { e,a,b,c,d };
        }
        else {
            if (g.less(e, b)) { 
                return { a,e,b,c,d };
            }
            else {
                return { a,b,e,c,d };
            }
        }
    }
    else {                              
        if (g.less(e, d)) {               
            return { a,b,c,e,d };
        }
        else {
            return { a,b,c,d,e };
        }
    }
}

// Режим 2: (5 шарів, 9 порівнянь)
array<int, 5> sort5_network(array<int, 5> v) {
    // L1
    cmpSwap_counted(v[0], v[1]);
    cmpSwap_counted(v[3], v[4]);
    // L2
    cmpSwap_counted(v[2], v[4]);
    cmpSwap_counted(v[2], v[3]);
    // L3
    cmpSwap_counted(v[0], v[3]);
    cmpSwap_counted(v[1], v[4]);
    // L4
    cmpSwap_counted(v[0], v[2]);
    cmpSwap_counted(v[1], v[3]);
    // L5
    cmpSwap_counted(v[1], v[2]);
    return v;
}

// Паралельний запуск мережі для багатьох 5-ок
void sort_batches_network(vector<array<int, 5>>& batches) {
#pragma omp parallel for schedule(static)
    for (int i = 0; i < (int)batches.size(); ++i) {
        batches[i] = sort5_network(batches[i]);
    }
}

bool allDistinct(const array<int, 5>& v) {
    array<int, 5> t = v; sort(t.begin(), t.end());
    for (int i = 1; i < 5; ++i) if (t[i] == t[i - 1]) return false;
    return true;
}
bool isSorted(const array<int, 5>& v) {
    for (int i = 1; i < 5; ++i) if (v[i] < v[i - 1]) return false;
    return true;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    cout << "Mode: 1=Adaptive <=7, 2=Parallel network, 3=Benchmark batches\n";
    int mode; cin >> mode;

    if (mode == 1 || mode == 2) {
        array<int, 5> v;
        cout << "Input 5 DISTINCT integers (a b c d e): ";
        for (int i = 0; i < 5; ++i) cin >> v[i];
        if (!allDistinct(v)) { cout << "Numbers must be pairwise distinct.\n"; return 0; }

        g.cnt = 0;
        double t0 = omp_get_wtime();
        array<int, 5> out = (mode == 1) ? sort5_adaptive_7(v) : sort5_network(v);
        double t1 = omp_get_wtime();

        cout << (mode == 1 ? "[Adaptive<=7] " : "[Network] ") << "Sorted: ";
        for (int x : out) cout << x << ' '; cout << "\n";
        cout << "Comparisons: " << g.cnt << "\n";
        cout << "Time: " << (t1 - t0) << " s\n";
        cout << "OK? " << (isSorted(out) ? "YES" : "NO") << "\n";
    }
    else if (mode == 3) {
        int M = 200000, threads = 0;
        cout << "Batches (M): "; cin >> M;
        cout << "Threads (0=auto): "; cin >> threads;
        if (threads > 0) omp_set_num_threads(threads);

        // генеруємо M випадкових п'ятірок
        std::mt19937 rng(123456);
        std::uniform_int_distribution<int> d(1, 1000000);
        vector<array<int, 5>> data(M);
        for (int i = 0; i < M; ++i) {
            do {
                for (int j = 0; j < 5; ++j) data[i][j] = d(rng);
            } while (!allDistinct(data[i]));
        }

        // Тест на масштабованість
        g.cnt = 0;
        double t0 = omp_get_wtime();
        sort_batches_network(data);
        double t1 = omp_get_wtime();

        // перевірка, чи все окей
        bool ok = true;
        for (auto& v : data) if (!isSorted(v)) { ok = false; break; }

        cout << "[Network batch] time=" << (t1 - t0) << " s, "
            << "avg comparisons per 5-tuple ~ " << (double)g.cnt / M
            << ", OK? " << (ok ? "YES" : "NO") << "\n";
    }
    else {
        cout << "Unknown mode.\n";
    }
    return 0;
}
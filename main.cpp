#include <algorithm>
#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>
#include <iomanip>
#include <cstdlib>
#include <mpi.h>

using namespace std;

// Последовательное умножение матриц
void multiplySequential(
    const vector<double>& A,
    const vector<double>& B,
    vector<double>& C,
    int n
) {
    for (int i = 0; i < n; i++) {
        for (int k = 0; k < n; k++) {
            for (int j = 0; j < n; j++) {
                C[i * n + j] +=
                    A[i * n + k] * B[k * n + j];
            }
        }
    }
}

// Инициализация матриц
void initializeMatrices(
    vector<double>& A,
    vector<double>& B,
    int n
) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            A[i * n + j] = ((i + j) % 10) + 1;
            B[i * n + j] = ((i * 2 + j) % 10) + 1;
        }
    }
}

int main(int argc, char** argv) {

    MPI_Init(&argc, &argv);

    int rank, size;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Размер матриц
    int n = 1000;

    if (rank == 0 && argc > 1) {
        n = atoi(argv[1]);

        if (n <= 0) {
            cerr << "Error: matrix size must be positive." << endl;
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    // Передаём размер всем процессам
    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);

    vector<double> A, B, C;

    // Матрицы создаёт только главный процесс
    if (rank == 0) {
        A.resize(n * n);
        B.resize(n * n);
        C.resize(n * n, 0.0);

        initializeMatrices(A, B, n);
    }

    // Последовательное вычисление для сравнения
    double sequentialTime = 0.0;

    if (rank == 0) {
        vector<double> Cseq(n * n, 0.0);

        auto start = chrono::high_resolution_clock::now();

        multiplySequential(A, B, Cseq, n);

        auto end = chrono::high_resolution_clock::now();

        sequentialTime =
            chrono::duration<double>(end - start).count();

        cout << fixed << setprecision(6);
        cout << "Matrix size: " << n << " x " << n << endl;
        cout << "MPI processes: " << size << endl;
        cout << "Sequential time: "
             << sequentialTime << " seconds" << endl;
    }

    // Распределяем строки между процессами
    vector<int> sendCounts(size);
    vector<int> displacements(size);

    int baseRows = n / size;
    int remainder = n % size;

    int localRows = baseRows + (rank < remainder ? 1 : 0);

    int rowStart = rank * baseRows + min(rank, remainder);

    for (int p = 0; p < size; p++) {
        int rows = baseRows + (p < remainder ? 1 : 0);

        sendCounts[p] = rows * n;
        displacements[p] =
            (p * baseRows + min(p, remainder)) * n;
    }

    vector<double> localA(localRows * n);
    vector<double> localC(localRows * n, 0.0);
    vector<double> localB(n * n);

    // Измеряем параллельное время
    MPI_Barrier(MPI_COMM_WORLD);

    double parallelStart = MPI_Wtime();

    // Распределяем части матрицы A
    MPI_Scatterv(
        rank == 0 ? A.data() : nullptr,
        sendCounts.data(),
        displacements.data(),
        MPI_DOUBLE,
        localA.data(),
        localRows * n,
        MPI_DOUBLE,
        0,
        MPI_COMM_WORLD
    );

    // Передаём матрицу B всем процессам
    if (rank == 0) {
        localB = B;
    }

    MPI_Bcast(
        localB.data(),
        n * n,
        MPI_DOUBLE,
        0,
        MPI_COMM_WORLD
    );

    // Каждый процесс вычисляет свою часть C
    for (int i = 0; i < localRows; i++) {
        for (int k = 0; k < n; k++) {
            for (int j = 0; j < n; j++) {
                localC[i * n + j] +=
                    localA[i * n + k] * localB[k * n + j];
            }
        }
    }

    // Собираем результирующую матрицу
    MPI_Gatherv(
        localC.data(),
        localRows * n,
        MPI_DOUBLE,
        rank == 0 ? C.data() : nullptr,
        sendCounts.data(),
        displacements.data(),
        MPI_DOUBLE,
        0,
        MPI_COMM_WORLD
    );

    double localTime = MPI_Wtime() - parallelStart;
    double parallelTime = 0.0;

    // Находим максимальное время среди процессов
    MPI_Reduce(
        &localTime,
        &parallelTime,
        1,
        MPI_DOUBLE,
        MPI_MAX,
        0,
        MPI_COMM_WORLD
    );

    // Проверяем правильность результата и выводим замеры
    if (rank == 0) {

        vector<double> Cseq(n * n, 0.0);
        multiplySequential(A, B, Cseq, n);

        double maxError = 0.0;

        for (int i = 0; i < n * n; i++) {
            maxError = max(maxError, abs(C[i] - Cseq[i]));
        }

        double speedup = sequentialTime / parallelTime;
        double efficiency = speedup / size * 100.0;

        cout << "Parallel time: " << parallelTime
             << " seconds" << endl;

        cout << "Speedup: " << speedup << endl;
        cout << "Efficiency: " << efficiency << "%" << endl;

        cout << "Maximum error: " << maxError << endl;

        cout << "Result: "
             << (maxError < 1e-9 ? "CORRECT" : "INCORRECT")
             << endl;
    }

    MPI_Finalize();

    return 0;
}


#include "check.h"
#include "kernels.h"

using libMesh::RealTensorValue;
using libMesh::RealVectorValue;
using namespace pytec3d;

namespace
{
    const std::vector<double> weights{0.5, 2.0};
    // 2 quadrature points, 3 shape functions
    const QpDofTable<double> scalar{{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}};
    const QpDofTable<RealVectorValue> vector{{{1, 0, 0}, {0, 2, 0}, {1, 1, 1}}, {{0, 0, 3}, {1, 2, 3}, {0, 1, 0}}};
} // namespace

TEST(kernel_mass_matrix)
{
    const CoefficientValues<double> c{{10.0}, false};
    libMesh::DenseMatrix<double> full, symmetric;
    kernel::matrix(scalar, c.view(), scalar, weights, full);
    kernel::matrix<true>(scalar, c.view(), scalar, weights, symmetric);
    CHECK(full.m() == 3 && full.n() == 3);
    for (unsigned int i = 0; i < 3; ++i)
        for (unsigned int j = 0; j < 3; ++j)
        {
            CHECK_NEAR(full(i, j), 10.0 * (0.5 * scalar[0][i] * scalar[0][j] + 2.0 * scalar[1][i] * scalar[1][j]));
            CHECK_NEAR(full(i, j), symmetric(i, j));
        }
}

TEST(kernel_tensor_matrix)
{
    // A tensor that is not symmetric, one value per point: test . (C trial)
    const RealTensorValue c0(1, 2, 3, 4, 5, 6, 7, 8, 9), c1(0, 1, 0, -1, 0, 0, 0, 0, 2);
    const CoefficientValues<RealTensorValue> c{{c0, c1}, true};
    libMesh::DenseMatrix<double> out;
    kernel::matrix(vector, c.view(), vector, weights, out);
    for (unsigned int i = 0; i < 3; ++i)
        for (unsigned int j = 0; j < 3; ++j)
            CHECK_NEAR(out(i, j), 0.5 * (vector[0][i] * (c0 * vector[0][j])) + 2.0 * (vector[1][i] * (c1 * vector[1][j])));
}

TEST(kernel_vector_couplings)
{
    // test scalar, coefficient vector, trial vector; and its transpose, test vector, trial scalar
    const CoefficientValues<RealVectorValue> c{{RealVectorValue(1, -2, 3)}, false};
    libMesh::DenseMatrix<double> a, b;
    kernel::matrix(scalar, c.view(), vector, weights, a);
    kernel::matrix(vector, c.view(), scalar, weights, b);
    for (unsigned int i = 0; i < 3; ++i)
        for (unsigned int j = 0; j < 3; ++j)
            CHECK_NEAR(a(i, j), b(j, i));
}

TEST(kernel_right_hand_side)
{
    const CoefficientValues<RealVectorValue> js{{RealVectorValue(1, 2, 3), RealVectorValue(0, 0, 4)}, true};
    libMesh::DenseVector<double> out;
    kernel::vector(vector, js.view(), weights, out);
    for (unsigned int i = 0; i < 3; ++i)
        CHECK_NEAR(out(i), 0.5 * (vector[0][i] * js.values[0]) + 2.0 * (vector[1][i] * js.values[1]));
}

TEST(kernel_applied_is_the_table_times_the_solution)
{
    const CoefficientValues<double> c{{3.0}, false};
    libMesh::DenseVector<double> u(3);
    for (unsigned int j = 0; j < 3; ++j)
        u(j) = 1.0 + j;
    std::vector<RealVectorValue> values(2);
    kernel::add_applied(c.view(), vector, u, values);
    QpDofTable<RealVectorValue> table;
    kernel::table(c.view(), vector, table);
    for (std::size_t qp = 0; qp < 2; ++qp)
    {
        RealVectorValue sum;
        for (unsigned int j = 0; j < 3; ++j)
            sum += table[qp][j] * u(j);
        CHECK_NEAR((sum - values[qp]).norm(), 0.0);
    }
}

TEST(kernel_products_that_exist)
{
    CHECK((kernel::has_block<double, double, double>));
    CHECK((kernel::has_block<RealVectorValue, RealTensorValue, RealVectorValue>));
    CHECK((kernel::has_source<RealVectorValue, RealVectorValue>));
}

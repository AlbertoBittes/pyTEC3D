/**
 * @file solver_state.h
 * @brief SolverState: what a solve leaves to the next one, besides the model: the status vectors, by name.
 *
 * The vectors are in the order of the mesh (points, cells), the same on every rank: they do not depend on the partition.
 */
#pragma once

#include <cstddef>
#include <map>
#include <string>
#include <vector>

#include <libmesh/numeric_vector.h>
#include <libmesh/system.h>

namespace pytec3d
{
    using SolverState = std::map<std::string, std::vector<double>>;

    /** @brief The vector @p name of @p state, of @p size values (any size: -1); aborts when it is missing. */
    const std::vector<double> &state_vector(const SolverState &state, const std::string &name, long long size = -1);

    /** @brief The values of @p vector on the DOFs of @p system: [point][variable, component]. Collective. */
    std::vector<double> point_values(const libMesh::System &system, const libMesh::NumericVector<libMesh::Number> &vector);

    /** @brief The inverse of point_values(): fills @p vector (GHOSTED: the ghost values too). Collective. */
    void set_point_values(const libMesh::System &system, const std::vector<double> &values, const std::string &name,
                          libMesh::NumericVector<libMesh::Number> &vector);
} // namespace pytec3d

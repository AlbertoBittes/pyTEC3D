/**
 * @file parallel_elements.h
 * @brief parallel_elements(): the element loops on the threads.
 */
#pragma once

#include <algorithm>
#include <cstddef>
#include <exception>

#include <libmesh/libmesh.h>

#include "element_builder.h"

namespace pytec3d
{
    /** @brief Elements computed on the threads, then added in element order: the work of a chunk at a time in memory. */
    constexpr std::size_t kChunk = 4096;

    /**
     * @brief fn(builder, i) for i in [begin, end) on the threads of libMesh (n_threads()), each thread with its own
     * ElementBuilder (made by @p make). An exception of a thread is rethrown after the loop.
     */
    template <typename Make, typename Fn>
    void parallel_elements(std::size_t begin, std::size_t end, Make &&make, Fn &&fn)
    {
        std::exception_ptr failure;
        const int threads = std::max(1, static_cast<int>(libMesh::n_threads()));
#pragma omp parallel num_threads(threads)
        {
            ElementBuilder builder = make();
#pragma omp for schedule(dynamic, 16)
            for (std::size_t i = begin; i < end; ++i)
            {
                try
                {
                    fn(builder, i);
                }
                catch (...)
                {
#pragma omp critical(pytec3d_element_failure)
                    if (!failure)
                        failure = std::current_exception();
                }
            }
        }
        if (failure)
            std::rethrow_exception(failure);
    }
} // namespace pytec3d

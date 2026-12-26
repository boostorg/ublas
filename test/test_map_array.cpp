// Distributed under the Boost Software License, Version 1.0.
// (See accompanying file LICENSE_1_0.txt or copy at
// http://www.boost.org/LICENSE_1_0.txt)

#include <boost/numeric/ublas/storage_sparse.hpp>
#include <boost/core/lightweight_test.hpp>
#include <cstddef>
#include <utility>

int main () {
    typedef boost::numeric::ublas::map_array<std::size_t, int> array_type;

    array_type source;
    const array_type empty (source);
    BOOST_TEST (empty.empty ());

    source.reserve (8);
    source.insert (std::make_pair (2u, 11));
    source.insert (std::make_pair (5u, 17));
    array_type copy (source);

    BOOST_TEST_EQ (copy.size (), 2u);
    BOOST_TEST_EQ (copy.begin ()[0].first, 2u);
    BOOST_TEST_EQ (copy.begin ()[0].second, 11);
    BOOST_TEST_EQ (copy.begin ()[1].first, 5u);
    BOOST_TEST_EQ (copy.begin ()[1].second, 17);

    copy.begin ()->second = 42;
    BOOST_TEST_EQ (source.begin ()[0].second, 11);
    BOOST_TEST_EQ (source.begin ()[1].second, 17);

    return boost::report_errors ();
}

# Общие заголовки уже защищены от повторного включения. При совместном
# использовании SGS и GRFS оба файла должны относиться к одной версии.
file(READ "${source}/neighbor_search.h" search)
file(READ "${source}/gaussian_surface/neighbor_search.h" shim)
string(REPLACE "#pragma once" "" shim "${shim}")
string(REPLACE "#include \"../neighbor_search.h\"" "${search}" shim "${shim}")
file(READ "${source}/gaussian_surface/surface_statistics.h" statistics)

foreach(name IN ITEMS sgs_compact grfs_compact)
    file(READ "${source}/gaussian_surface/${name}.h" header)
    string(REPLACE "#include \"neighbor_search.h\"" "${shim}" header "${header}")
    string(REPLACE "#include \"surface_statistics.h\"" "${statistics}" header "${header}")
    if(header MATCHES "#include *\"")
        message(FATAL_ERROR "Unresolved project dependency in ${name}.h")
    endif()
    file(WRITE "${destination}/gaussian_surface/${name}.h" "${header}")
endforeach()

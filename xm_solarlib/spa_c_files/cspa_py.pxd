cdef extern from "spa.h":
    ctypedef enum:
        SPA_ZA, SPA_ZA_INC, SPA_ZA_RTS, SPA_ALL

    ctypedef struct spa_data_DateTime:
        int year
        int month
        int day
        int hour
        int minute
        double second
        double delta_ut1
        double delta_t
        double time_zone
    
    ctypedef struct spa_data_LocalInput:
        double longitude
        double latitude

        double elevation

        double pressure

        double temperature

        double slope

        double azm_rotation

        double atmos_refract

        int function

    ctypedef struct spa_data_Output:
        double e0
        double e
        double zenith
        double azimuth_astro
        double azimuth
        double incidence

        double suntransit
        double sunrise
        double sunset

    ctypedef struct spa_data:
        spa_data_DateTime dateTime
        spa_data_LocalInput localInput
        spa_data_Output output

    int spa_calculate(spa_data *spa)
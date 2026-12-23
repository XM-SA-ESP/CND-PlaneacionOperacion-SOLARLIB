cimport cspa_py

def spa_calc(year, month, day, hour, minute, second, time_zone, latitude,
        longitude, elevation, pressure, temperature, delta_t,
        delta_ut1=0, slope=30.0, azm_rotation=-10, atmos_refract=0.5667):

    cdef cspa_py.spa_data spa

    spa.dateTime.year = year
    spa.dateTime.month = month
    spa.dateTime.day = day
    spa.dateTime.hour = hour
    spa.dateTime.minute = minute
    spa.dateTime.second = second
    spa.dateTime.time_zone = time_zone
    spa.dateTime.delta_ut1 = delta_ut1
    spa.dateTime.delta_t = delta_t
    spa.localInput.longitude = longitude
    spa.localInput.latitude = latitude
    spa.localInput.elevation = elevation
    spa.localInput.pressure = pressure
    spa.localInput.temperature = temperature
    spa.localInput.slope = slope
    spa.localInput.azm_rotation = azm_rotation
    spa.localInput.atmos_refract = atmos_refract
    spa.localInput.function = cspa_py.SPA_ALL

    err = cspa_py.spa_calculate(&spa)

    return spa
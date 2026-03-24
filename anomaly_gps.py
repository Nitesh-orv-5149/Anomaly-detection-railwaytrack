import math
from geopy.distance import geodesic


def calc_anomaly_gps(img_width, img_height, cam_fov, anomaly_coord_x, anomaly_coord_y, roll, yaw, pitch, drone_lat, drone_lon, drone_alt):
    dx_pix = anomaly_coord_x - img_width/2 
    dy_pix = img_height/2 - anomaly_coord_y

    r = math.radians(roll)
    dx_rot = dx_pix * math.cos(r) - dy_pix * math.sin(r)
    dy_rot = dx_pix * math.sin(r) + dy_pix * math.cos(r)

    deg_per_pixel = cam_fov/img_height

    alpha_x = deg_per_pixel * dx_rot
    alpha_y = deg_per_pixel * dy_rot + (pitch + 90)

    dist_x = drone_alt * math.tan(math.radians(alpha_x))
    dist_y = drone_alt * math.tan(math.radians(alpha_y))

    total_dist = math.sqrt(dist_x**2 + dist_y**2)

    rel_bearing = math.degrees(math.atan2(dist_x, dist_y))
    abs_bearing = (rel_bearing + yaw) % 360

    target = geodesic(meters=total_dist).destination((drone_lat, drone_lon), abs_bearing)

    return target.latitude, target.longitude

sample_loc = calc_anomaly_gps(1920, 1080, 84, 1400, 900, 2, 45, 80, 10.7589, 78.8132, 30)
print(f"sample gps location of anomaly: {sample_loc}")
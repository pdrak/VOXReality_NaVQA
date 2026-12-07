setlocal enabledelayedexpansion
docker stop voxreality_navqa
docker cp voxreality_navqa:/history .
docker rm voxreality_navqa

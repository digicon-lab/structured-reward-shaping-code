#!/usr/bin/env bash

# Download and install CARLA
mkdir carla-0.9.8
cd carla-0.9.8
wget https://carla-releases.s3.us-east-005.backblazeb2.com/Linux/CARLA_0.9.8.tar.gz
#wget https://carla-releases.s3.us-east-005.backblazeb2.com/Linux/AdditionalMaps_0.9.6.tar.gz
tar -xf CARLA_0.9.8.tar.gz
#tar -xf AdditionalMaps_0.9.6.tar.gz
rm CARLA_0.9.8.tar.gz
#rm AdditionalMaps_0.9.8.tar.gz
cd ..

## To build and run the docker container

The container predicts gestures from landmark files, not from videos: every `.npz` file in the input folder needs `world_body_landmarks` and `fps`. It writes one `<file>_predictions.csv` per file. Build it from the repository folder:

```bash
docker build -t envisionhg_detector_docker -f docker/dockerfile .
```
Model Options: 'cnn_b' or 'lightgbm'
```bash
docker run --rm  -v path/to/input:/input -v path/to/output:/output envisionhg_detector_docker --input_folder /input --output_folder /output --model 'lightgbm'
```

## To upload the docker container
```bash
docker tag envisionhg_detector_docker USERNAME/envisionhgdetector_docker:latest
docker push USERNAME/envisionhgdetector_docker:latest
```

Then use it as (model = lightgbm or cnn_b)
```bash
docker pull USERNAME/envisionhgdetector_docker:latest
docker run --rm -v path/to/input/folder:/input  -v path/to/output/folder:/output USERNAME/envisionhgdetector_docker:latest --input_folder /input --output_folder /output  --model 'lightgbm'
```

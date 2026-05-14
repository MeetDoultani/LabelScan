import boto3

def detect_labels(photo, bucket):
    client = boto3.client(
        'rekognition',
        region_name='ap-south-1'  # change to your region
    )

    response = client.detect_labels(
        Image={
            'S3Object': {
                'Bucket': 'meet-aws-project-bucket',  # your bucket name
                'Name': 'win.jpg'       # your image filename
            }
        },
        MaxLabels=10,
        MinConfidence=70
    )

    print(f"Labels detected in '{photo}':\n")
    for label in response['Labels']:
        print(f"  {label['Name']} — {label['Confidence']:.2f}% confidence")

# Call the function
detect_labels('win.jpg', 'meet-aws-project-bucket')
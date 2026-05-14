from flask import Flask, request, jsonify
from flask_cors import CORS
import boto3
from botocore.exceptions import ClientError, NoCredentialsError

app = Flask(__name__)
CORS(app)

def get_clients(access_key, secret_key, region):
    session = boto3.Session(
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name=region
    )
    return session.client('s3'), session.client('rekognition')


@app.route('/api/list-images', methods=['POST'])
def list_images():
    data = request.json
    bucket = data.get('bucket', '').strip()
    access_key = data.get('access_key', '').strip()
    secret_key = data.get('secret_key', '').strip()
    region = data.get('region', 'ap-south-1').strip()

    if not all([bucket, access_key, secret_key]):
        return jsonify({'error': 'Missing bucket name or credentials'}), 400

    try:
        s3, _ = get_clients(access_key, secret_key, region)
        paginator = s3.get_paginator('list_objects_v2')
        images = []
        for page in paginator.paginate(Bucket=bucket):
            for obj in page.get('Contents', []):
                key = obj['Key']
                if key.lower().endswith(('.jpg', '.jpeg', '.png')):
                    images.append({
                        'key': key,
                        'size': obj['Size'],
                        'last_modified': obj['LastModified'].isoformat()
                    })
        return jsonify({'images': images, 'count': len(images)})

    except ClientError as e:
        code = e.response['Error']['Code']
        if code == 'NoSuchBucket':
            return jsonify({'error': f'Bucket "{bucket}" not found'}), 404
        elif code in ('AccessDenied', 'InvalidAccessKeyId', 'SignatureDoesNotMatch'):
            return jsonify({'error': 'Invalid credentials or access denied'}), 403
        return jsonify({'error': str(e)}), 500
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/detect-labels', methods=['POST'])
def detect_labels():
    data = request.json
    bucket = data.get('bucket', '').strip()
    photo = data.get('photo', '').strip()
    access_key = data.get('access_key', '').strip()
    secret_key = data.get('secret_key', '').strip()
    region = data.get('region', 'ap-south-1').strip()
    max_labels = int(data.get('max_labels', 10))
    min_confidence = float(data.get('min_confidence', 70))

    if not all([bucket, photo, access_key, secret_key]):
        return jsonify({'error': 'Missing required fields'}), 400

    try:
        s3, rekognition = get_clients(access_key, secret_key, region)

        response = rekognition.detect_labels(
            Image={'S3Object': {'Bucket': bucket, 'Name': photo}},
            MaxLabels=max_labels,
            MinConfidence=min_confidence,
            Features=['GENERAL_LABELS']
        )

        presigned_url = s3.generate_presigned_url(
            'get_object',
            Params={'Bucket': bucket, 'Key': photo},
            ExpiresIn=3600
        )

        labels = []
        for label in response['Labels']:
            labels.append({
                'name': label['Name'],
                'confidence': round(label['Confidence'], 2),
                'categories': [c['Name'] for c in label.get('Categories', [])],
                'parents': [p['Name'] for p in label.get('Parents', [])],
                'instances': len(label.get('Instances', []))
            })

        labels.sort(key=lambda x: x['confidence'], reverse=True)
        return jsonify({'labels': labels, 'photo': photo, 'count': len(labels), 'url': presigned_url})

    except ClientError as e:
        code = e.response['Error']['Code']
        if code == 'InvalidS3ObjectException':
            return jsonify({'error': f'Image "{photo}" not found in bucket or region mismatch'}), 404
        elif code in ('AccessDenied', 'InvalidAccessKeyId'):
            return jsonify({'error': 'Invalid credentials or access denied'}), 403
        return jsonify({'error': str(e)}), 500
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print("Starting Rekognition Label Generator...")
    print("Open http://localhost:5000 in your browser")
    app.run(debug=True, port=5000)
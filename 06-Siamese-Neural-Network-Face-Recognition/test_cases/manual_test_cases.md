# Manual (webcam) test cases - fill in while running `python app.py`

| Test Case ID | Test Description | Input / Action | Expected Output | Actual Output | Status |
|---|---|---|---|---|---|
| M01 | Detect face | Run `python face_detection.py`, look at camera | Green box around face | To be filled | Pass/Fail |
| M02 | Register user 1 | App > Register New User, enter name | "registered successfully" message | To be filled | Pass/Fail |
| M03 | Register user 2 | Same, different person | "registered successfully" message | To be filled | Pass/Fail |
| M04 | Recognise user 1 | App > Start Face Recognition | Green box + user 1 name | To be filled | Pass/Fail |
| M05 | Recognise user 2 | Same with user 2 | Green box + user 2 name | To be filled | Pass/Fail |
| M06 | Unknown person | Third person in front of camera | Red box + "Unknown User" | To be filled | Pass/Fail |
| M07 | No face in frame | Cover the camera / look away | "No face detected" | To be filled | Pass/Fail |
| M08 | Multiple faces (TC12) | Two people in frame | Each face labelled separately | To be filled | Pass/Fail |
| M09 | View users | App > View Registered Users | Both users listed | To be filled | Pass/Fail |
| M10 | Delete user | App > Delete Registered User | User removed from list | To be filled | Pass/Fail |
| M11 | Threshold effect | Move threshold slider low (0.1) and high (1.5) | Low: genuine user rejected; high: unknown accepted | To be filled | Pass/Fail |

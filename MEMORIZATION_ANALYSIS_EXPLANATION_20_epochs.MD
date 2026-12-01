# Notes about this document
This is in many ways a copy of the previous report, as this pertains to exactly the same intention and model type with the only difference being that it was trained for 20 epochs instead of 10. 

Additionally, all the same conclusions that pertained to the last model also pertain to this instantiation. 
We performed all the same analyses, where the primary check again was passed. 
In the supplementary checks, we did a manual review of some of the flagged cases that persisted after diversity filtering was enabled. These were cases where the model had excess performance in training compared to test. 
The manual review revealed that mostly this *was* also low diversity behavior but with more unique tokens. Patterns were typically a recurring medical event which gives both the contact information regarding the specialty, region, etc - as well as the actual underlying event. The model could then repeat those sequences, presumably because it learned that these events were monitored afterwards. 

None of the other checks warranted further attention, and we defer to the previous report for the overall reason for the checks and their conclusions. 
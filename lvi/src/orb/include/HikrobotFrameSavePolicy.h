#pragma once

class HikrobotFrameSavePolicy
{
public:
    explicit HikrobotFrameSavePolicy(double interval_sec)
        : interval_sec_(interval_sec) {}

    bool shouldSave(double t)
    {
        if (!has_saved_ || t-last_saved_sec_ >= interval_sec_) {
            has_saved_=true;
            last_saved_sec_=t;
            return true;
        }
        return false;
    }

private:
    double interval_sec_;
    double last_saved_sec_=0.0;
    bool has_saved_=false;
};

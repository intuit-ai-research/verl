#!/bin/bash
# Script to check if the dummy reward function is being called in training logs

LOG_FILE="${1:-verl_demo.log}"

if [ ! -f "$LOG_FILE" ]; then
    echo "❌ Log file not found: $LOG_FILE"
    echo "Usage: $0 <log_file>"
    exit 1
fi

echo "=" >> "80"
echo "🔍 Checking SPIN Training Logs for Dummy Reward Function Usage"
echo "=" * 80
echo ""
echo "📄 Log file: $LOG_FILE"
echo ""

# Check for dummy reward calls
echo "1️⃣ Checking for dummy reward function calls..."
REWARD_CALLS=$(grep -c "🎯 DUMMY REWARD CALLED" "$LOG_FILE" || true)
if [ "$REWARD_CALLS" -gt 0 ]; then
    echo "   ✅ Found $REWARD_CALLS dummy reward function calls!"
    echo ""
    echo "   Sample calls:"
    grep -A 5 "🎯 DUMMY REWARD CALLED" "$LOG_FILE" | head -30
else
    echo "   ❌ No dummy reward function calls found"
    echo "   This might mean:"
    echo "     - Training hasn't started generating responses yet"
    echo "     - The custom reward function isn't being used"
    echo "     - The reward calculation hasn't been triggered"
fi

echo ""
echo "2️⃣ Checking for custom reward function configuration..."
CONFIG_FOUND=$(grep -c "custom_reward_function" "$LOG_FILE" || true)
if [ "$CONFIG_FOUND" -gt 0 ]; then
    echo "   ✅ Custom reward function configuration found!"
    grep -A 2 "custom_reward_function" "$LOG_FILE" | head -10
else
    echo "   ❌ No custom reward function configuration in logs"
fi

echo ""
echo "3️⃣ Checking for reward computation..."
REWARD_CALC=$(grep -c "reward_calc\|reward/rewards/mean" "$LOG_FILE" || true)
if [ "$REWARD_CALC" -gt 0 ]; then
    echo "   ✅ Found $REWARD_CALC reward calculation references"
    echo "   Sample metrics:"
    grep "reward/rewards" "$LOG_FILE" | tail -5
else
    echo "   ⚠️  No reward calculation metrics found yet"
fi

echo ""
echo "4️⃣ Checking for generation phase..."
GEN_FOUND=$(grep -c "generate_sequences\|generation end" "$LOG_FILE" || true)
if [ "$GEN_FOUND" -gt 0 ]; then
    echo "   ✅ Found $GEN_FOUND generation references"
else
    echo "   ⚠️  Generation phase not started yet"
fi

echo ""
echo "=" * 80
echo "💡 Tips:"
echo "   - If you see '🎯 DUMMY REWARD CALLED', your function is working!"
echo "   - If you don't see it yet, training might still be initializing"
echo "   - Check real-time logs with: tail -f $LOG_FILE | grep -E '🎯|DUMMY'"
echo "=" * 80




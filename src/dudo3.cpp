#include <iostream>
#include <string>
#include <sstream>
#include <vector>
#include <optional>
#include <array>
#include <map>
#include <random>
#include <cassert>
#include <iomanip>


static const int NUM_SIDES = 6;
static const int NUM_ACTIONS = (2 * NUM_SIDES) + 1;
static const int DUDO = NUM_ACTIONS - 1;
static const int claimNum[] = {1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2};
static const int claimRank[] = {2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6, 1};

using History = std::array<int, 3>; // last three claims, -1 if not yet made

std::string claimHistoryToString(const History& history) {
    std::ostringstream sb;
    bool first = true;
    for (auto it = history.rbegin(); it != history.rend(); ++it) {
        int action = *it;
        if (action != -1) {
            if (!first) sb << ", ";
            sb << claimNum[action] << "*" << claimRank[action];
            first = false;
        }
    }
    return sb.str();
}

int infoSetToInteger(int playerRoll, const History& history) {
    int infoSetNum = playerRoll - 1;
    for (int action : history) {
        infoSetNum = infoSetNum * (NUM_ACTIONS + 1) + (action + 1);
    }
    return infoSetNum;
}

double dudoUtility(int playerRoll, int opponentRoll, int lastClaim) {
    int claimNumVal = claimNum[lastClaim];
    int claimRankVal = claimRank[lastClaim];
    int count = 0;
    if (playerRoll == claimRankVal || playerRoll == 1) count++;
    if (opponentRoll == claimRankVal || opponentRoll == 1) count++;
    return count < claimNumVal ? 1.0 : -1.0;
}

class Node {
    std::vector<double> regretSum;
    std::vector<double> strategy;
    std::vector<double> strategySum;
    double u;
    double pPlayer;
    double pOpponent;
    friend class Dudo3Trainer;

public:
    Node(int numActions) : regretSum(numActions, 0.0), strategy(numActions, 0.0), strategySum(numActions, 0.0), u(0.0), pPlayer(0.0), pOpponent(0.0) {}
    const std::vector<double>& getStrategy() {
        double normalizingSum = 0.0;
        for (int a = 0; a < strategy.size(); a++) {
            strategy[a] = regretSum[a] > 0 ? regretSum[a] : 0;
            normalizingSum += strategy[a];
        }
        for (int a = 0; a < strategy.size(); a++) {
            if (normalizingSum > 0) {
                strategy[a] /= normalizingSum;
            } else {
                strategy[a] = 1.0 / strategy.size();
            }
            strategySum[a] += pPlayer * strategy[a];
        }
        return strategy;
    }

    const std::vector<double>& getCurrentStrategy() const {
        return strategy;
    }

    std::vector<double> getAverageStrategy() const {
        std::vector<double> average = strategySum;
        double sum = 0.0;
        for (double value : average)
            sum += value;

        if (sum > 0.0) {
            for (double& value : average)
                value /= sum;
        } else {
            for (double& value : average)
                value = 1.0 / average.size();
        }
        return average;
    }
};

class Dudo3Trainer {
    std::vector<History> topoHistories;
    std::map<int, Node> nodeMap; // maps info set numbers to nodes, key is playerRoll + lastClaims encoded as integer
public:
    Dudo3Trainer() : nodeMap() {
        topoHistories.emplace_back(History{-1, -1, -1});
        for (int claim1 = 0; claim1 < DUDO; claim1++) {
            topoHistories.emplace_back(History{claim1, -1, -1});
            for (int claim2 = 0; claim2 < claim1; claim2++) {
                topoHistories.emplace_back(History{claim1, claim2, -1});
                for (int claim3 = 0; claim3 < claim2; claim3++) {
                    topoHistories.emplace_back(History{claim1, claim2, claim3});
                }
            }
        }
        for (History history : topoHistories) {
            int numActions = history[0] == -1 ? DUDO : DUDO - history[0];
            for (int i = 1; i <= NUM_SIDES; i++) {
                int nodeId = infoSetToInteger(i, history);
                nodeMap.emplace(nodeId, numActions);
            }
        }
        assert(nodeMap.size() == 1794);
    }

    void train(int iterations) {
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_int_distribution<int> dist(0, NUM_SIDES-1);
        std::vector<double> regret(NUM_ACTIONS, 0.0); // array to store util for each action at a node
        double utilitySum = 0.0;
        for (int i = 0 ; i < iterations; i++) {
            // Predetermine the chance outcomes at all reachable chance nodes in L. Roll dice for both players.
            int playerRoll[2] = { dist(gen) + 1, dist(gen) + 1 };
            // Initialize initial node
            int initialNodeId = infoSetToInteger(playerRoll[0], {-1, -1, -1});
            Node& initialNode = nodeMap.at(initialNodeId);
            initialNode.pPlayer = initialNode.pOpponent = 1.0;
            // Traverse the game tree and update regrets and strategy sums 
            /* Need a proper way to iterate the game states (lastClaims) {-1, -1, -1}, {4, -1, -1}, {2, 0, -1}, {2, 1, 0} */
            for (const History& history : topoHistories) {
                for (int roll = 1; roll <= NUM_SIDES; roll++) {
                    int currentNodeId = infoSetToInteger(roll, history);
                    Node &node = nodeMap.at(currentNodeId);
                    if (node.pPlayer == 0.0 && node.pOpponent == 0.0) {
                        continue; // this node is not reachable in this iteration
                    }
                    const std::vector<double>& actionProb = node.getStrategy();
                    for (int a = 0; a < actionProb.size(); a++) {
                        int nextClaim = history[0] + 1 + a;
                        if (nextClaim == DUDO) {
                            continue; // DUDO is terminal, so it has no child reach to propagate.
                        }
                        int childNodeId = infoSetToInteger(playerRoll[0]+playerRoll[1]-roll, {nextClaim, history[0], history[1]});
                        Node& childNode = nodeMap.at(childNodeId);
                        childNode.pPlayer += node.pOpponent;
                        childNode.pOpponent += actionProb[a] * node.pPlayer;
                    }
                }
            }
            // Backpropagate utilities and update regrets
            // order: {11, 10, 8}, {11, 6, 4}, {11, 5, -1}, {7, 6, 4}, {6, 4, 2}, {3, 1, 0} ...
            for (auto it = topoHistories.rbegin(); it != topoHistories.rend(); ++it) {
                const History& history = *it;
                for (int roll = 1; roll <= NUM_SIDES; roll++) {
                    int currentNodeId = infoSetToInteger(roll, history);
                    Node &node = nodeMap.at(currentNodeId);
                    if (node.pPlayer == 0.0 && node.pOpponent == 0.0) {
                        continue; // this node is not reachable in this iteration
                    }
                    const std::vector<double>& actionProb = node.getCurrentStrategy();
                    node.u = 0.0;
                    for (int a = 0; a < actionProb.size(); a++) {
                        int nextClaim = history[0] + 1 + a;
                        if (nextClaim == DUDO) {
                            regret[a] = dudoUtility(playerRoll[0], playerRoll[1], history[0]);
                            
                        } else {
                            int childNodeId = infoSetToInteger(playerRoll[0]+playerRoll[1]-roll, {nextClaim, history[0], history[1]});
                            Node& childNode = nodeMap.at(childNodeId);
                            regret[a] = -childNode.u;
                        }
                        node.u += actionProb[a] * regret[a];
                    }
                    // Accumulate regrets
                    for (int a = 0; a < actionProb.size(); a++) {
                        node.regretSum[a] += (regret[a] - node.u) * node.pOpponent;
                    }
                    node.pOpponent = 0.0;
                    node.pPlayer = 0.0;
                }
            }
            utilitySum += initialNode.u;
        }

        std::cout << std::fixed << std::setprecision(6);
        std::cout << "Average player 1 utility: "
                  << utilitySum / iterations << "\n\n";
        std::cout << "Roll\tHistory\tAverage strategy\n";

        for (const History& history : topoHistories) {
            const std::string historyString = claimHistoryToString(history);
            for (int roll = 1; roll <= NUM_SIDES; roll++) {
                const Node& node = nodeMap.at(infoSetToInteger(roll, history));
                const std::vector<double> averageStrategy = node.getAverageStrategy();

                std::cout << roll << '\t'
                          << (historyString.empty() ? "-" : historyString)
                          << '\t';

                for (std::size_t a = 0; a < averageStrategy.size(); a++) {
                    if (a > 0) {
                        std::cout << ", ";
                    }

                    const int action = history[0] + 1 + static_cast<int>(a);
                    if (action == DUDO) {
                        std::cout << "DUDO";
                    } else {
                        std::cout << claimNum[action] << '*' << claimRank[action];
                    }
                    std::cout << '=' << averageStrategy[a];
                }
                std::cout << '\n';
            }
        }
    }
};

int main() {
    Dudo3Trainer trainer;
    trainer.train(1000000);
    return 0;
}

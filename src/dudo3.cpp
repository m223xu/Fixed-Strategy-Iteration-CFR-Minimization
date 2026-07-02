#include <iostream>
#include <string>
#include <sstream>
#include <vector>
#include <optional>
#include <array>
#include <map>
#include <random>


static const int NUM_SIDES = 6;
static const int NUM_ACTIONS = (2 * NUM_SIDES) + 1;
static const int DUDO = NUM_ACTIONS - 1;
static const int claimNum[] = {1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2};
static const int claimRank[] = {2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6, 1};

std::string claimHistoryToString(const std::array<int, 3>& lastClaims) {
    std::ostringstream sb;
    bool first = true;
    for (int action : lastClaims) {
        if (action != -1) {
            if (!first) sb << ", ";
            if (action == DUDO)
                sb << "DUDO";
            else
                sb << claimNum[action] << "*" << claimRank[action];
            first = false;
        }
    }
    return sb.str();
}

int infoSetToInteger(int playerRoll, const std::array<int, 3>& lastClaims) {
    int infoSetNum = playerRoll - 1;
    for (int action : lastClaims) {
        infoSetNum = infoSetNum * (NUM_ACTIONS + 1) + (action + 1);
    }
    return infoSetNum;
}


class Node {
    std::vector<double> regretSum;
    std::vector<double> strategy;
    std::vector<double> strategySum;
    double u;
    double pPlayer;
    double pOpponent;
    int visits;
    friend class Dudo3Trainer;

public:
    Node(int numActions) : regretSum(numActions, 0.0), strategy(numActions, 0.0), strategySum(numActions, 0.0), u(0.0), pPlayer(0.0), pOpponent(0.0), visits(0) {}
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

    std::vector<double> getAverageStrategy() {
        double normalizingSum = 0.0;
        for (int a = 0; a < strategySum.size(); a++) {
            normalizingSum += strategySum[a];
        }
        for (int a = 0; a < strategySum.size(); a++) {
            if (normalizingSum > 0) {
                strategySum[a] = strategySum[a] / normalizingSum;
            } else {
                strategySum[a] = 1.0 / strategySum.size();
            }
        }
        return strategySum;
    }
};

class Dudo3Trainer {
    std::map<int, Node> nodeMap; // maps info set numbers to nodes, key is playerRoll + lastClaims encoded as integer
public:
    Dudo3Trainer() : nodeMap() {
        for (int i = 1; i <= NUM_SIDES; i++) {
            for (int claim1 = -1; claim1 < NUM_ACTIONS; claim1++) {
                for (int claim2 = -1; claim2 <= claim1; claim2++) {
                    for (int claim3 = -1; claim3 <= claim2; claim3++) {
                        int nodeId = infoSetToInteger(i, {claim1, claim2, claim3});
                        if (claim1 == -1) {
                            nodeMap.emplace(nodeId, Node(NUM_ACTIONS - 1)); // Initial claim can be any of the 12 claims, but not DUDO
                        } else {
                            nodeMap.emplace(nodeId, Node(NUM_ACTIONS - 1 - claim1));
                        }
                    }
                }
            }
        }
    }

    void train(int iterations) {
        std::random_device rd;
        std::mt19937 gen(rd());
        for (int i = 0 ; i < iterations; i++) {
            // Predetermine the chance outcomes at all reachable chance nodes in L. Roll dice for both players.
            int playerRoll[2] = { (gen() % NUM_SIDES) + 1, (gen() % NUM_SIDES) + 1 };
            // Initialize initial node
            int initialNodeId = infoSetToInteger(playerRoll[0], {-1, -1, -1});
            Node& node = nodeMap.at(initialNodeId);
            node.visits = 1;
            node.pPlayer = node.pOpponent = 1.0;
            const std::vector<double>& actionProb = node.getStrategy();
            // Traverse the game tree and update regrets and strategy sums 
            /* Need a proper way to iterate the game states (lastClaims) {-1, -1, -1}, {4, -1, -1}, {2, 0, -1}, {2, 1, 0} */
            for (int claim1 = 0; claim1 < NUM_ACTIONS - 1; claim1++) {
                int nextNodeId = infoSetToInteger(playerRoll[1], {claim1, -1, -1});
                Node& nextNode = nodeMap.at(nextNodeId);
                nextNode.visits = 1;
                nextNode.pPlayer += node.pOpponent; // which is 1.0 at this point
                nextNode.pOpponent += actionProb[claim1] * node.pPlayer; // which is 1.0 at this point
                
            }
            for (int claim1 = 0; claim1 < NUM_ACTIONS - 1; claim1++) {
                int currentNodeId = infoSetToInteger(playerRoll[1], {claim1, -1, -1});
                Node &node = nodeMap.at(currentNodeId);
                const std::vector<double>& actionProb = node.getStrategy(); // strat for player 2
                for (int claim2 = claim1 + 1; claim2 < NUM_ACTIONS; claim2++) {
                    int nextNodeId = infoSetToInteger(playerRoll[0], {claim2, claim1, -1});
                    Node& nextNode = nodeMap.at(nextNodeId);
                    nextNode.visits += node.visits;
                    nextNode.pPlayer += node.pOpponent;
                    nextNode.pOpponent += actionProb[claim2 - claim1 - 1] * node.pPlayer;
                }
            }
            for (int claim1 = 0; claim1 < NUM_ACTIONS - 2; claim1++) {
                for (int claim2 = claim1 + 1; claim2 < NUM_ACTIONS - 1; claim2++) {
                    int currentNodeId = infoSetToInteger(playerRoll[0], {claim2, claim1, -1});
                    Node &node = nodeMap.at(currentNodeId);
                    const std::vector<double>& actionProb = node.getStrategy(); // strat for player 1
                    for (int claim3 = claim2 + 1; claim3 < NUM_ACTIONS; claim3++) {
                        int nextNodeId = infoSetToInteger(playerRoll[1], {claim3, claim2, claim1});
                        Node& nextNode = nodeMap.at(nextNodeId);
                        nextNode.visits += node.visits;
                        nextNode.pPlayer += node.pOpponent;
                        nextNode.pOpponent += actionProb[claim3 - claim2 - 1] * node.pPlayer;
                    }
                }
            }
            // Backpropagate utilities and update regrets
        }
    }
};
